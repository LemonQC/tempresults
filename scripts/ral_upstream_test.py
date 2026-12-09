import math,tempfile
from pathlib import Path
import torch
from ral_upstream_gomp_source import FlashMHA,exact_nodes
# Compatibility attention must agree with explicit dot product, including gradients.
torch.manual_seed(2);m=FlashMHA(32,4);x=torch.randn(3,17,32,requires_grad=True);mask=torch.ones(3,17,dtype=torch.bool);mask[:,14:]=False
y,_=m(x,mask);q,k,v=m.Wqkv(x).reshape(3,17,3,4,8).unbind(2);q,k,v=[t.transpose(1,2) for t in (q,k,v)];scores=(q@k.transpose(-1,-2))/math.sqrt(8);scores=scores.masked_fill(~mask[:,None,None,:],-torch.inf);expected=m.out_proj((scores.softmax(-1)@v).transpose(1,2).reshape(3,17,32));torch.testing.assert_close(y,expected,atol=1e-6,rtol=1e-5);g1=torch.autograd.grad(y.sum(),x,retain_graph=True)[0];g2=torch.autograd.grad(expected.sum(),x)[0];torch.testing.assert_close(g1,g2,atol=1e-6,rtol=1e-5)
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'fixture.py';p.write_text('def original(a):\n    return a * 2\n');assert exact_nodes(p,['original'],{})['original'](3)==6
print('PASS: SDPA output, gradients and exact source loader; no upstream dependencies/physics tested')
