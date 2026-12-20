"""Memoize only two deterministic H14 encoder calls in a serial evaluation.

Keep ONE context open across ablations, with an unchanged eval-mode expert.
MatterSim, the panorama read guard, graph updates, action alignment and scoring
all run on every step. No assumption is made about the next instruction, choice
or physical path. Cached outputs are detached CPU copies in their original dtype.
"""
from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256

import torch


def _digest(args):
    """Fingerprint complete input values, including nested view IDs and masks."""
    h = sha256()

    def visit(x):
        if torch.is_tensor(x):
            # The explicit length and layout separate views with the same bytes.
            header = (str(x.device), str(x.dtype), tuple(x.shape), x.stride(),
                      x.numel() * x.element_size())
            h.update(b'T' + repr(header).encode() + b':')
            h.update(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
        elif isinstance(x, (tuple, list)):
            h.update((b'L' if isinstance(x, list) else b'P') + str(len(x)).encode() + b':')
            for item in x:
                visit(item)
        elif x is None or isinstance(x, (int, float, str)):
            payload = repr((type(x).__name__, x)).encode()
            h.update(b'S' + str(len(payload)).encode() + b':' + payload)
        else:
            raise TypeError(f'Unknown encoder input {type(x)}')

    visit(args)
    return h.digest()


@contextmanager
def cached(expert, limit_bytes=1536 * 1024**2, *, module=None):
    """Yield counters. limit_bytes bounds CPU tensor storage, excluding metadata.

    Evaluation is single-threaded and uses the same device and precision. The
    evaluate module override is scoped to this expert and restored on failure.
    """
    if module is None:
        import evaluate as module
    model = expert.model
    if limit_bytes < 0 or any(m.training for m in model.modules()):
        raise ValueError('Expected an eval-mode expert and nonnegative cache size')

    def versions():
        return [(id(t), None if t.is_inference() else t._version)
                for t in (*model.parameters(), *model.buffers())]

    original_versions = versions()
    store = OrderedDict()
    stats = dict(panorama_hits=0, panorama_misses=0, encode_hits=0, encode_misses=0,
                 bytes=0, entries=0, evictions=0, limit_bytes=limit_bytes)
    pano = model.forward_panorama_per_step
    had_override = 'forward_panorama_per_step' in vars(model)
    encode = module.encode

    def fetch(name, args, fn):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Encoder cache requires fixed evaluation under no_grad')
        if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
            # Do not mix precision policies in the cache.
            return fn()
        key = (name, _digest(args))
        if key in store:
            stats[name + '_hits'] += 1
            store.move_to_end(key)
            _, snapshots = store[key]
            return tuple(x.to(device, copy=True) for device, x in snapshots)
        stats[name + '_misses'] += 1
        outputs = fn()
        size = sum(x.numel() * x.element_size() for x in outputs)
        if size <= limit_bytes:
            while stats['bytes'] + size > limit_bytes:
                _, (old_size, _) = store.popitem(last=False)
                stats['bytes'] -= old_size
                stats['evictions'] += 1
            snapshots = tuple((x.device, x.detach().to('cpu', copy=True,
                                    memory_format=torch.contiguous_format)) for x in outputs)
            store[key] = (size, snapshots)
            stats['bytes'] += size
            stats['entries'] = len(store)
        return outputs

    def panorama(*args):
        return fetch('panorama', args, lambda: pano(*args))

    def encoded(owner, args):
        if owner is not model:
            return encode(owner, args)
        return fetch('encode', args, lambda: encode(owner, args))

    try:
        model.forward_panorama_per_step = panorama
        module.encode = encoded
        yield stats
        if versions() != original_versions:
            raise RuntimeError('Expert parameters changed during cached evaluation')
    finally:
        module.encode = encode
        if had_override:
            model.forward_panorama_per_step = pano
        else:
            del model.forward_panorama_per_step
        store.clear()


def _test():
    from types import SimpleNamespace

    class Toy(torch.nn.Module):
        def forward_panorama_per_step(self, value, ids):
            return value * 2, value.bool()

    def encode(model, args):
        return args[0] + 1, args[1].clone()

    m = Toy().eval()
    module = SimpleNamespace(encode=encode)
    expert = SimpleNamespace(model=m)
    x = torch.arange(6, dtype=torch.float32).view(2, 3)
    ref = x * 2
    with torch.inference_mode(), cached(expert, 100, module=module) as stats:
        ids = [[None, 'a']]
        m.forward_panorama_per_step(x, ids)[0].zero_()
        y, _ = m.forward_panorama_per_step(x.clone(), ids)
        assert torch.equal(y, ref)
        y.add_(5)
        assert torch.equal(m.forward_panorama_per_step(x, ids)[0], ref)
        ids[0][1] = 'b'
        m.forward_panorama_per_step(x, ids)
        assert stats['panorama_hits'] == 2 and stats['panorama_misses'] == 2
        args = (x, torch.ones(2, dtype=torch.bool), ids)
        module.encode(m, args)
        assert torch.equal(module.encode(m, args)[0], x + 1)
        args[1][0] = False
        assert not module.encode(m, args)[1][0]
        x[0, 0] = 12
        assert module.encode(m, args)[0][0, 0] == 13
        assert stats['encode_hits'] == 1 and stats['encode_misses'] == 3
        assert stats['bytes'] <= 100 and stats['evictions'] > 0
    assert module.encode is encode and 'forward_panorama_per_step' not in vars(m)
    try:
        with cached(expert, module=module):
            raise LookupError('expected')
    except LookupError:
        pass
    assert module.encode is encode and 'forward_panorama_per_step' not in vars(m)
    assert len({_digest(z) for z in (x, x.reshape(-1), x.view(torch.int32))}) == 3
    print('Replay checks passed', stats)


if __name__ == '__main__':
    _test()
