"""Load upstream code without importing Isaac. Only simulator-bound dependencies are adapted."""
import ast, hashlib, importlib, importlib.util, sys, types, json, subprocess
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch import nn
import torch.nn.functional as F

# Compatibility adapter for the old flash-attn v1 interface. Keep Wqkv and
# out_proj checkpoint keys and use PyTorch's scaled-dot-product attention.
class FlashAttention(nn.Module):
    def __init__(self, attention_dropout=0., **kw):
        super().__init__(); self.dropout=attention_dropout
    def forward(self,qkv,key_padding_mask=None,need_weights=False,causal=False,**kw):
        if need_weights: raise NotImplementedError('Use upstream forward_slow for attention weights')
        q,k,v=(x.transpose(1,2) for x in qkv.unbind(2))
        mask=None if key_padding_mask is None else key_padding_mask[:,None,None,:].bool()
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=self.dropout if self.training else 0.,is_causal=causal)
        return y.transpose(1,2).contiguous(),None
class FlashMHA(nn.Module):
    def __init__(self,embed_dim,num_heads,bias=True,batch_first=True,attention_dropout=0.,causal=False,device=None,dtype=None,**kw):
        super().__init__(); assert batch_first; self.num_heads=num_heads; self.causal=causal
        self.Wqkv=nn.Linear(embed_dim,3*embed_dim,bias=bias,device=device,dtype=dtype)
        self.out_proj=nn.Linear(embed_dim,embed_dim,bias=bias,device=device,dtype=dtype)
        self.inner_attn=FlashAttention(attention_dropout)
    def forward(self,x,key_padding_mask=None,need_weights=False,**kw):
        y,w=self.inner_attn(self.Wqkv(x).reshape(*x.shape[:2],3,self.num_heads,-1),key_padding_mask,need_weights,self.causal)
        return self.out_proj(y.flatten(2)),w

def exact_nodes(path,names,scope):
    """Execute exact original definitions, not hand-transcribed formulas."""
    tree=ast.parse(path.read_text()); nodes=[]
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:nodes.append(node)
    if {n.name for n in nodes} != set(names):raise RuntimeError(f'Upstream definitions changed: {path} {names}')
    mod=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])
    ast.fix_missing_locations(mod);exec(compile(mod,str(path),'exec'),scope);return {k:scope[k] for k in names}

def load(repo,checkpoint):
    repo=Path(repo).resolve(); checkpoint=Path(checkpoint).resolve()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    from pytorch3d.transforms import quaternion_apply,matrix_to_quaternion
    from importlib.metadata import version
    if version('rsl-rl-lib')!='3.0.1':raise RuntimeError('Use rsl-rl-lib==3.0.1; do not upgrade Torch')
    sys.path.insert(0,str(repo));import lib
    # Avoid lib.learn/__init__ eagerly importing Isaac-dependent student modules.
    pkg=types.ModuleType('lib.learn');pkg.__path__=[str(repo/'lib/learn')];sys.modules['lib.learn']=pkg;lib.learn=pkg
    try:importlib.import_module('flash_attn.flash_attention');backend='upstream_flash_v1'
    except ImportError:
        # Load upstream point_mae with only its old flash-attn import substituted.
        path=repo/'lib/learn/point_mae.py'; spec=importlib.util.spec_from_file_location('lib.learn.point_mae',path);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
        tree=ast.parse(path.read_text()); hits=[n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module=='flash_attn.flash_attention']
        if len(hits)!=1:raise RuntimeError('unexpected FlashAttention source')
        tree.body.remove(hits[0]);mod.__dict__.update(FlashMHA=FlashMHA,FlashAttention=FlashAttention);exec(compile(tree,str(path),'exec'),mod.__dict__);backend='torch_sdpa_compat'
    icp=importlib.import_module('lib.learn.icp');orig=icp.get_icp_model
    def local_checkpoint(*args,**kw):
        kw['ckpt']=str(checkpoint);return orig(*args,**kw)
    icp.get_icp_model=local_checkpoint
    ac=importlib.import_module('lib.learn.general_manip_actorcritic');ppo=importlib.import_module('lib.learn.general_manip_ppo')
    class SceneEntityCfg:
        def __init__(self,name,**kw):self.name=name
    scope=dict(torch=torch,F=F,math=__import__('math'),SceneEntityCfg=SceneEntityCfg,math_utils=NS(quat_apply=quaternion_apply,quat_from_matrix=matrix_to_quaternion))
    sources={'lib/tasks/gomp_rl_env.py':['StickyTargetManager','_preprocess_auto_target'],'lib/tasks/mdp/terminations.py':['object_manip_success_auto'],'lib/tasks/mdp/rewards.py':['exp_potential','reach_object_potential','manip_object_auto_softsticky','energy_penalty']}
    for file,names in sources.items():exact_nodes(repo/file,names,scope)
    files=list(sources)+['lib/learn/general_manip_actorcritic.py','lib/learn/general_manip_ppo.py','lib/learn/icp.py','lib/learn/point_mae.py','lib/tasks/franka/agents/rsl_rl_ppo_cfg_gomp.py','lib/tasks/gomp_env_cfg.py']
    manifest=dict(commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),files={f:hashlib.sha256((repo/f).read_bytes()).hexdigest() for f in files},checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),attention_backend=backend,actor=ac.GeneralManipActorCritic.__module__,algorithm=ppo.GeneralManipPPO.__module__)
    return NS(ac=ac,ppo=ppo,fn=NS(**scope),manifest=manifest)
