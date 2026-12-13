"""Build train2 inputs separately, preserving the initial training implementation byte-for-byte."""
import sys,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
net=here/'net'
def source():
    return (net/'paired.py').read_text()+'\n'+(net/'factor.py').read_text()
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir()
    shutil.copy2(here/'go.sh',out/'go.sh')
    shutil.copyfile(net/'data.py',out/'data.py')
    (out/'paired.py').write_text(source())
    train=(net/'train.py').read_text().replace("['paired','independent','root']","['factored','unlinked','flat','root']")
    train=train.replace("'paired'","'factored'").replace('paired only','factored only').replace('match paired','match factored')
    train=train.replace('paired/branch.pt','factored/branch.pt').replace('epoch=26','epoch=16').replace('flip_weight=3.','flip_weight=1.5')
    train=train.replace('conditional_weight=.3','conditional_weight=.12')
    (out/'train.py').write_text(train)
