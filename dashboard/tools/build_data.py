"""Rebuild the notebook split and export every number the dashboard shows (reads only notebook artefacts + ML-1M)."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]; DATA = ROOT/'data/ml-1m'; RES = ROOT/'results'
SEED = 42
rd = lambda f: pd.read_csv(DATA/f, sep='::', engine='python', encoding='latin-1', names=None)
ratings = pd.read_csv(DATA/'ratings.dat', sep='::', engine='python', encoding='latin-1', names=['userId','movieId','rating','timestamp'])
movies  = pd.read_csv(DATA/'movies.dat',  sep='::', engine='python', encoding='latin-1', names=['movieId','title','genres'])
ratings['dt'] = pd.to_datetime(ratings.timestamp, unit='s')

# ---- notebook 01 pipeline (identical) ----
ratings['u'] = ratings.userId.astype('category').cat.codes
item_cat = ratings.movieId.astype('category'); ratings['i'] = item_cat.cat.codes
ratings = ratings.rename(columns={'rating':'r','timestamp':'t'})
N_U, N_I = int(ratings.u.max())+1, int(ratings.i.max())+1
ratings = ratings.sort_values(['u','t','i'], kind='stable').reset_index(drop=True)
pos = ratings.groupby('u').cumcount()+1
frac = pos/ratings.groupby('u').u.transform('size')
ratings['split'] = np.select([frac<=.8, frac<=.9], ['train','val'], default='test')
tr, va, te = (ratings[ratings.split==s] for s in ('train','val','test'))
print('split', len(tr), len(va), len(te))
assert (len(tr),len(va),len(te)) == (797758, 99692, 102759)
GP = ["Film-Noir","Documentary","Animation","Western","Musical","War","Horror","Sci-Fi","Children's","Crime","Mystery","Fantasy","Adventure","Romance","Thriller","Action","Comedy","Drama"]
dom = lambda g: next((x for x in GP if x in set(g.split('|'))), 'Other')
items = pd.DataFrame({'i':np.arange(N_I),'movieId':item_cat.cat.categories.values}).merge(movies,on='movieId',how='left')
items['dom_genre'] = items.genres.map(dom)
trainval = pd.concat([tr,va], ignore_index=True)
pop_tv = np.bincount(trainval.i.values, minlength=N_I).astype(float)
items['n_tv'] = pop_tv.astype(int)
n_r = len(ratings)

# ---- EDA ----
per_user = ratings.groupby('userId').size(); per_item = ratings.groupby('movieId').size().sort_values(ascending=False)
cum = np.cumsum(per_item.values)/per_item.sum()
top20 = float(cum[int(np.ceil(.2*len(per_item)))-1]); half = float((np.searchsorted(cum,.5)+1)/len(per_item))
vc = ratings.r.value_counts().sort_index()
monthly = ratings.set_index('dt').resample('ME').size()
edges = np.unique(np.round(np.logspace(np.log10(per_user.min()), np.log10(per_user.max()), 21)).astype(int))
hist,_ = np.histogram(per_user, bins=edges)
mv = movies.copy(); mv['g'] = mv.genres.str.split('|')
g_cnt = mv.explode('g').g.value_counts()
g_mean = ratings.merge(mv[['movieId','g']], on='movieId').explode('g').groupby('g').r.agg(['mean','count']).sort_values('mean')
ranks = np.unique(np.round(np.geomspace(1, len(per_item), 160)).astype(int))
D = {}
D['meta'] = dict(n_ratings=int(n_r), n_users=N_U, n_movies=N_I, n_catalogue=int(len(movies)),
    sparsity_pct=round(100*(1-n_r/(N_U*N_I)),2), density_pct=round(100*n_r/(N_U*N_I),2),
    global_mean=round(float(ratings.r.mean()),3), period=[str(ratings.dt.min().date()), str(ratings.dt.max().date())],
    train=len(tr), val=len(va), test=len(te), seed=SEED, n_eval_users=5821,
    cold_items_val_pct=round(100*float((~va.i.isin(tr.i)).mean()),3), cold_items_test_pct=round(100*float((~te.i.isin(tr.i)).mean()),3),
    min_user_ratings=int(per_user.min()), pct_items_lt10=12.0)
D['rating_dist'] = dict(labels=[int(x) for x in vc.index], counts=[int(x) for x in vc.values])
D['over_time'] = dict(labels=[d.strftime('%Y-%m') for d in monthly.index], counts=[int(x) for x in monthly.values])
D['user_activity'] = dict(median=int(per_user.median()), max=int(per_user.max()), min=int(per_user.min()), bin_edges=[int(x) for x in edges], hist=[int(x) for x in hist])
D['longtail'] = dict(rank=[int(r) for r in ranks], count=[int(per_item.values[r-1]) for r in ranks], cum=[round(float(cum[r-1]),4) for r in ranks],
    top20_share_pct=round(100*top20,1), half_pct_movies=round(100*half,1))
gc = g_cnt.head(14)[::-1]
D['genres_common'] = dict(labels=list(gc.index), counts=[int(x) for x in gc.values])
D['genre_mean'] = dict(labels=list(g_mean.index), means=[round(float(x),4) for x in g_mean['mean']], counts=[int(x) for x in g_mean['count']], overall=round(float(ratings.r.mean()),3))

# ---- results (notebook artefacts) ----
mf = json.load(open(RES/'mf_results.json')); bl = json.load(open(RES/'baselines_results.json'))
a, b = mf['mf_rmse_opt'], mf['mf_rank_opt']
D['rating_results'] = [
  dict(name='Global mean', rmse=bl['rating']['Global mean']['rmse'], mae=bl['rating']['Global mean']['mae']),
  dict(name='Bias model', rmse=bl['rating']['Bias model (\u03bc+b_u+b_i)']['rmse'], mae=bl['rating']['Bias model (\u03bc+b_u+b_i)']['mae']),
  dict(name='Item-kNN', sub='mean-centred, k=200', rmse=bl['rating']['Item-kNN (mean-centred)']['rmse'], mae=bl['rating']['Item-kNN (mean-centred)']['mae']),
  dict(name='Biased MF / SGD', sub=f"k={a['k']}, \u03bb={a['lam']}", rmse=a['rmse'], mae=a['mae'])]
rk = lambda n,s,d: dict(name=n, sub=s, recall=d['recall'], ndcg=d['ndcg'], coverage=d['coverage'], avg_pop=d['avg_pop_pct'])
D['ranking_results'] = [
  rk('Most-Popular','',bl['ranking']['Most-Popular']), rk('Item-kNN','k=50, shrink=100',bl['ranking']['Item-kNN']),
  rk('Biased MF (RMSE-tuned)',f"k={a['k']}, \u03bb={a['lam']}",a['rank']), rk('Biased MF (nDCG-tuned)',f"k={b['k']}, \u03bb={b['lam']}",b['rank']),
  rk('PureSVD','k=20 (extension)',bl['ranking']['PureSVD (k=20)'])]
D['mf_factors_only'] = dict(rmse_opt=a['rank_factors_only'], rank_opt=b['rank_factors_only'])
D['mf_final'] = dict(rmse_opt=dict(k=a['k'],lam=a['lam'],epochs=a['epochs']), rank_opt=dict(k=b['k'],lam=b['lam'],epochs=b['epochs']),
    k50=mf['mf_k50_viz'], rank_opt_rmse=b['rmse'], rank_opt_mae=b['mae'])

# ---- tuning ----
g = pd.read_csv(RES/'mf_grid.csv')
D['mf_grid'] = dict(k=sorted(g.k.unique().tolist()), lam=sorted(g.lam.unique().tolist()),
    cells=[dict(k=int(r.k), lam=float(r.lam), epoch=int(r.best_epoch), rmse=r.val_rmse, recall=r.val_recall10, ndcg=r.val_ndcg10, cov=r.val_coverage) for r in g.itertuples()])
D['lr_schedules'] = [  # printed in notebook 02 (k=50, lam=0.05, 40 epochs)
  dict(name='constant \u03b3=0.005', best=0.8633, epoch=40, final=0.8633), dict(name='constant \u03b3=0.01', best=0.8630, epoch=25, final=0.8675),
  dict(name='constant \u03b3=0.02', best=0.8656, epoch=14, final=0.8755), dict(name='decay \u03b30=0.02, \u00d70.9/epoch', best=0.8626, epoch=40, final=0.8626),
  dict(name='decay \u03b30=0.03, \u00d70.85/epoch', best=0.8622, epoch=40, final=0.8622)]
sp_ = pd.read_csv(RES/'mf_sparsity_study.csv'); D['sparsity_study'] = dict(frac=sp_.frac.tolist(), n=sp_.n_ratings.tolist(), rmse=sp_.test_rmse.tolist())
pg = pd.read_csv(RES/'puresvd_grid.csv'); D['puresvd_grid'] = dict(k=pg.k.tolist(), recall=pg.val_recall10.tolist(), ndcg=pg.val_ndcg10.tolist(), best=20)
kg = pd.read_csv(RES/'itemknn_grid.csv'); D['itemknn_grid'] = kg.round(5).to_dict('records')

# ---- popularity bias ----
pb = pd.read_csv(RES/'popularity_bias.csv')
D['popularity_bias'] = [dict(model=r[0], coverage=r[1], gini=r[2], mean_pop=r[3], tail=r[4], lt50=r[5]) for r in pb.itertuples(index=False)]

# ---- cold start buckets (recomputed exactly as notebook 04) ----
te_ = te.reset_index(drop=True)
n_u_tv = np.bincount(trainval.u.values, minlength=N_U)
preds = {'Bias model':'test_pred_bias.npy','Item-kNN':'test_pred_itemknn.npy','Biased MF (SGD)':'test_pred_mf_rmse_opt.npy'}
tdf = te_.copy(); tdf['n_user']=n_u_tv[tdf.u.values]; tdf['n_item']=pop_tv[tdf.i.values]
for n,f in preds.items(): tdf[n]=(np.clip(np.load(RES/f),1,5)-tdf.r.values)**2
def bucket(col,bins,labels):
    """Test RMSE of each model per bucket of the given activity column."""
    bb=pd.cut(tdf[col],bins=bins,labels=labels,right=True)
    o=tdf.groupby(bb,observed=True)[list(preds)].mean().pow(.5); o['share']=100*bb.value_counts(normalize=True).reindex(o.index); return o
ub=bucket('n_user',[0,30,60,120,250,np.inf],['20-30','31-60','61-120','121-250','>250'])
ib=bucket('n_item',[-1,0,10,50,200,1000,np.inf],['0 (unseen)','1-10','11-50','51-200','201-1000','>1000'])
print(ub.round(4)); print(ib.round(4))
chk = float(np.sqrt(np.mean((np.clip(np.load(RES/'test_pred_bias.npy'),1,5)-te_.r.values)**2))); print('bias RMSE check', chk)
assert abs(chk-0.9288)<5e-4
cs = lambda t: dict(labels=list(t.index), share=[round(float(x),3) for x in t.share], **{k:[round(float(x),4) for x in t[k]] for k in preds})
D['coldstart'] = dict(user=cs(ub), item=cs(ib), models=list(preds))

# ---- item-factor maps ----
sel = np.where(pop_tv>=50)[0]; genre = items.dom_genre.to_numpy(dtype=object)[sel]
SHOW = ["Drama","Comedy","Action","Horror","Sci-Fi","Romance","Thriller","Animation","Documentary","War"]
shares = pd.Series(genre).value_counts(normalize=True); chance = float((shares**2).sum())
maps, purity = {}, {}
for key,f in (('k10','mf_rmse_opt'),('k50','mf_k50_viz')):
    Qm = np.load(RES/f'{f}_params.npz')['Q'][sel]
    ts = TSNE(n_components=2, metric='cosine', init='pca', perplexity=30, learning_rate='auto', max_iter=1000, random_state=SEED).fit_transform(Qm)
    pc = PCA(n_components=2, random_state=SEED).fit_transform(Qm)
    maps[key] = dict(tsne=[[round(float(x),1),round(float(y),1)] for x,y in ts], pca=[[round(float(x),3),round(float(y),3)] for x,y in pc])
    _,idx = NearestNeighbors(n_neighbors=11, metric='cosine').fit(Qm).kneighbors(Qm)
    purity[key] = float((genre[idx[:,1:]]==genre[:,None]).mean())
print('purity',purity,'chance',chance)
D['embedding'] = dict(items=[dict(t=items.title.iloc[j], g=genre[n], p=int(pop_tv[j])) for n,j in enumerate(sel)], maps=maps, genres=SHOW,
    purity=dict(k10=round(purity['k10'],3), k50=round(purity['k50'],3), chance=round(chance,3)), n=len(sel))

# ---- similar movies (selected k=10 model, cosine, >=50 ratings) ----
Q = np.load(RES/'mf_rmse_opt_params.npz')['Q']; Qn = Q/(np.linalg.norm(Q,axis=1,keepdims=True)+1e-9); cand = np.where(pop_tv>=50)[0]
FEAT = ['Toy Story (1995)','Matrix, The (1999)','Godfather, The (1972)','Silence of the Lambs, The (1991)','Star Wars: Episode IV - A New Hope (1977)','Pulp Fiction (1994)','Jurassic Park (1993)','Shawshank Redemption, The (1994)','Terminator 2: Judgment Day (1991)','Forrest Gump (1994)','American Beauty (1999)','Aladdin (1992)']
sim = {}
for t in FEAT:
    j = int(items[items.title==t].i.iloc[0]); s = Qn[cand]@Qn[j]
    order = [c for c in cand[np.argsort(-s)] if c!=j][:8]
    sim[t] = dict(genres=items.genres[j], neighbors=[dict(title=items.title[c], genres=items.genres[c], sim=round(float(Qn[c]@Qn[j]),3)) for c in order])
D['similar'] = sim; D['feature_titles'] = FEAT

# ---- per-user qualitative lists from the saved Top-10 files ----
files = {'Most-Popular':'popular','Item-kNN':'itemknn','Biased MF (RMSE-tuned)':'mf_rmse_opt','Biased MF (nDCG-tuned)':'mf_rank_opt','PureSVD':'puresvd'}
tops = {n:np.load(RES/f'top10_{f}.npz') for n,f in files.items()}
evalu = tops['PureSVD']['users']
n_u_tv = np.bincount(trainval.u.values, minlength=N_U)
pick = [int(evalu[0]), int(evalu[len(evalu)//2])]
rng = np.random.default_rng(SEED); pick += [int(x) for x in rng.choice(evalu, 10, replace=False)]
pick = list(dict.fromkeys(pick))[:12]
users = {}
for u in pick:
    liked = trainval[trainval.u==u].sort_values(['r','t'],ascending=[False,False]).head(6)
    held = te[(te.u==u)&(te.r>=4)]; heldset = set(held.i)
    recs = {}
    for n,z in tops.items():
        row = z['top'][np.searchsorted(z['users'],u)]
        recs[n] = [dict(title=items.title[c], genres=items.genres[c], n=int(pop_tv[c]), hit=bool(c in heldset)) for c in row]
    users[str(u)] = dict(n_ratings=int(n_u_tv[u]), liked=[dict(title=items.title[i], rating=int(r)) for i,r in zip(liked.i,liked.r)],
        held=[items.title[i] for i in held.i.values[:8]], n_held=int(len(held)), recs=recs)
D['user_recs'] = users; D['sample_users'] = pick; D['model_names'] = list(files)
OUT = ROOT/'dashboard/js/data.js'
OUT.write_text("/* Generated from the notebooks' results/ artefacts (see build_data.py). Do not edit by hand. */\nwindow.DATA = " + json.dumps(D, separators=(',',':'), ensure_ascii=False) + ';\n', encoding='utf-8')
print('ok', OUT.stat().st_size)
