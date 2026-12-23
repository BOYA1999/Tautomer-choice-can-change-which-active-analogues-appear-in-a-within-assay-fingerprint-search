"""Encode the read-only text collection. No activities or assay labels are passed to either model."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import torch
from prepare import *
import re
os.environ.update(HF_HOME=str(cache/'hf'),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
from tokenizers import Tokenizer
import torch
torch.set_num_threads(3)
torch.manual_seed(20261214);torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
device=os.environ.get('R5_DEVICE','cuda' if torch.cuda.is_available() else 'cpu')
def tokens(sm):
    t=Tokenizer.from_file(str(models/'chem/tokenizer.json'))
    u=Tokenizer.from_file(str(models/'mol/tokenizer.json'))
    pat=re.compile(r'\[[^\]]+\]|Br|Cl|%\d\d|.')
    codes={k:[] for k in ['chem','mol','atom']}
    stat=[]
    for s in sm:
        h=t.encode(s); j=u.encode(s); parts=pat.findall(s)
        assert ''.join(parts)==s
        a=[t.token_to_id(x) for x in parts]
        a=[h.ids[0]]+[t.token_to_id('[UNK]') if x is None else x for x in a]+[h.ids[-1]]
        for k,v in zip(codes,[h.ids,j.ids,a]):codes[k].append(tuple(v))
        stat.append((len(h.ids),len(j.ids),len(a),int(''.join(h.tokens[1:-1])!=s),int(''.join(j.tokens[1:-1])!=s),int(t.token_to_id('[UNK]') in a)))
    tab=pd.DataFrame(stat,columns=['chem_length','mol_length','atom_length','chem_loss','mol_loss','atom_unknown'])
    for k in codes:
        look={};tab[k+'_id']=[look.setdefault(x,len(look)) for x in codes[k]]
    tab['ok']=((tab.chem_length<=514)&(tab.mol_length<=202)&(tab.atom_length<=514)).astype(int)
    csv(tab,cache/'token_quality.csv')
    return codes,tab.ok.to_numpy().astype(bool)
def load(name):
    if name=='chem':
        from transformers import RobertaModel,RobertaConfig
        path=models/'chem'
        cfg=RobertaConfig.from_json_file(path/'config.json')
        cfg._attn_implementation='eager'
        m=RobertaModel(cfg,add_pooling_layer=False)
        state=torch.load(path/'pytorch_model.bin',map_location='cpu',weights_only=True)
        sub={k[8:]:v for k,v in state.items() if k.startswith('roberta.') and k!='roberta.embeddings.position_ids'}
    else:
        from safetensors.torch import load_file
        sys.path.insert(0,str(work))
        from models.mol.configuration_molformer import MolformerConfig
        from models.mol.modeling_molformer import MolformerModel
        path=models/'mol'
        cfg=MolformerConfig.from_json_file(path/'config.json');cfg.deterministic_eval=True
        m=MolformerModel(cfg)
        sub={k.removeprefix('molformer.'):v for k,v in load_file(path/'model.safetensors',device='cpu').items() if k.startswith('molformer.')}
    m.load_state_dict(sub,strict=True)
    return m.eval().to(device)
@torch.inference_mode()
def batch(model,items):
    values=torch.nn.utils.rnn.pad_sequence([torch.tensor(t,dtype=torch.long) for t in items],batch_first=True,padding_value=model.config.pad_token_id).to(device)
    lengths=torch.tensor(list(map(len,items)),device=device).unsqueeze(1)
    ix=torch.arange(values.size(1),device=device)[None,:]
    keep=(ix<lengths);interior=keep & (ix>0) & (ix<lengths-1)
    answer=model(input_ids=values,attention_mask=keep.long())
    states=answer.last_hidden_state
    def avg(mask):return (states*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
    core=avg(interior)
    all_tokens=answer.pooler_output if getattr(answer,'pooler_output',None) is not None else avg(keep)
    return torch.stack((core,all_tokens),1).cpu().numpy()
def infer(k,seq,ok):
    model=load('mol' if k=='mol' else 'chem')
    unique=sorted(set(x for x,v in zip(seq,ok) if v),key=lambda x:(len(x),x))
    arr=np.empty((len(unique),2,model.config.hidden_size),dtype='float32')
    for i in range(0,len(unique),128):
        block=unique[i:i+128]
        arr[i:i+len(block)]=batch(model,block)
        if i%10240==0:print(k,i,len(unique),flush=True)
    check=np.linspace(0,len(unique)-1,52,dtype=int)
    subset=batch(model,[unique[i] for i in check])
    cross=(subset.astype('float64')*arr[check]).sum(-1)/np.linalg.norm(subset.astype('float64'),axis=2)/np.linalg.norm(arr[check].astype('float64'),axis=2)
    assert np.isfinite(arr).all() and np.min(cross)>.99999,(k,np.min(cross))
    look={s:i for i,s in enumerate(unique)}
    ids=[look.get(s,0) for s in seq]
    print(k,arr.shape,'rebatched agreement',float(cross.min()),flush=True)
    for col,name in enumerate({'chem':['ChemBERTa','ChemMean'],'mol':['MolCore','MoLFormer'],'atom':['ChemAtom']}[k]):
        data=arr[ids,col,:].copy()
        data[~ok]=0
        np.save(cache/(name+'.npy'),data)
    return dict(mode=k,unique_sequences=len(unique),dims=model.config.hidden_size,rebatched_min_cosine=float(cross.min()))
def main_embed():
    sm=pd.read_csv(cache/'strings.csv').smiles.tolist()
    codes,ok=tokens(sm)
    print('supported',ok.sum(),device,flush=True)
    info=[]
    for k in ['chem','mol','atom']:
        if len(sys.argv)>1 and k not in sys.argv:continue
        info.append(infer(k,codes[k],ok))
        torch.cuda.empty_cache()
    from importlib.metadata import version
    manifest={'model_files':{f.relative_to(models).as_posix():sha(f) for f in models.glob('*/*') if f.is_file()},'python':sys.version,'device':torch.cuda.get_device_name(0) if device=='cuda' else 'cpu','inputs':sha(cache/'strings.csv'),'packages':{n:version(n) for n in ['rdkit','pandas','numpy','scipy','torch','safetensors','transformers','tokenizers']},'inference':info}
    (out/'model_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
if __name__=='__main__':main_embed()
