import sys, importlib.util, torch, warnings, logging
sys.path.insert(0, "/home/rg/01_PROJECTS/DynVision-circe")
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
torch.set_num_threads(2)
from dynvision.models.circe import CIRCE as New
spec = importlib.util.spec_from_file_location("circe_head", "/tmp/circe-D3/circe_head.py")
head = importlib.util.module_from_spec(spec); spec.loader.exec_module(head)
Old = head.CIRCE
kw = dict(input_dims=(20, 3, 96, 96), n_classes=10, alpha=0.5, cbase=9, t_feedback=30)
for extra in ({}, {"nlmode": "relay"}, {"supralin": 2, "taumode": "all"}):
    torch.manual_seed(0); a = Old(**kw, **extra)
    torch.manual_seed(0); b = New(**kw, **extra)
    sa, sb = a.state_dict(), b.state_dict()
    same_keys = list(sa) == list(sb)
    same_w = same_keys and all(torch.equal(sa[k], sb[k]) for k in sa)
    x = torch.randn(2, 20, 3, 96, 96, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        oa, ob = a(x), b(x)
    print(extra, "keys", same_keys, "weights equal", same_w, "outputs equal", torch.equal(oa, ob))
