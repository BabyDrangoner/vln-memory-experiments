"""Only graph the small FP32 Router. No padding in the BF16 encoder."""

import torch


def capacity(n):
    return dict(
        text=(n, 80, 768),
        tm=(n, 80),
        g=(n, 40, 768),
        l=(n, 16, 768),
        gm=(n, 40),
        lm=(n, 16),
        d=(n, 40),
        p=(n, 40, 7),
        a=(n, 40, 16),
        dist=(n, 40, 40),
    )


def fits(x, shapes):
    return all(
        all(d <= end for d, end in zip(x[k].shape, lim, strict=True))
        for k, lim in shapes.items()
    )


def stage(buffers, x):
    """Mask the padded examples without creating all-invalid attention rows."""
    for k, t in buffers.items():
        t.fill_(-1 if k == "d" else 0)
        v = x[k]
        t[tuple(slice(s) for s in v.shape)].copy_(v)
    for k in ("tm", "lm", "gm"):
        buffers[k][len(x[k]) :, 0] = True


class Score(torch.nn.Module):
    def __init__(self, job):
        super().__init__()
        self.net = job.net
        # Fixed reference weights are not autograd inputs.
        self.reference = (job.anchor,)

    def forward(self, *values):
        x = dict(zip(capacity(0), values, strict=True))
        student = self.net(x)["f"]
        with torch.no_grad():
            anchor = self.reference[0](x)["f"]
        return torch.stack((student, anchor))


class RouterGraph:
    """Single inference graph or exactly one differentiable call per rollout."""

    def __init__(self, job, train):
        self.job = job
        self.train = train
        self.shapes = capacity(96 if train else 8)
        self.buffers = None
        self.calls = self.misses = 0

    def __call__(self, x):
        self.calls += 1
        if not fits(x, self.shapes):
            self.misses += 1
            if self.train:
                with torch.no_grad():
                    ref = self.job.anchor(x)["f"]
                return self.job.net(x)["f"], ref
            return self.job.net(x)["f"]
        if self.buffers is None:
            self.buffers = {k: x[k].new_empty(s) for k, s in self.shapes.items()}
            stage(self.buffers, x)
            if self.train:
                self.fn = torch.cuda.make_graphed_callables(
                    Score(self.job), tuple(self.buffers.values())
                )
            else:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.job.net(self.buffers)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.out = self.job.net(self.buffers)["f"]
        else:
            stage(self.buffers, x)
        n, a = x["gm"].shape
        if self.train:
            scores = self.fn(*self.buffers.values())
            return scores[0, :n, :a], scores[1, :n, :a].detach()
        self.graph.replay()
        return self.out[:n, :a]
