from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k], copy=False) for k in z.files}

def rmse(x):
    x=np.asarray(x,dtype=float); return float(np.sqrt(np.mean(x*x)))

def tex_escape(s: str) -> str:
    return s.replace('_','\\_')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',type=Path,required=True)
    ap.add_argument('--manuscript-dir',type=Path,required=True)
    args=ap.parse_args()
    root=args.project_root.resolve(); manuscript=args.manuscript_dir.resolve()
    rd=manuscript/'revision_data'; rd.mkdir(parents=True,exist_ok=True)
    figs=manuscript/'figures'; figs.mkdir(parents=True,exist_ok=True)

    # Dependence-sensitive conformal summary
    thin_file=root/'outputs/astlingen/publication_upgrade/publication_tables/thinned_conformal_sensitivity.csv'
    if not thin_file.is_file(): raise FileNotFoundError(thin_file)
    thin=pd.read_csv(thin_file)
    allv=thin[(thin.condition=='all') & (thin.nominal_coverage.round(6)==0.95)].copy()
    allv.to_csv(rd/'thinned_conformal_all_values.csv',index=False)
    lines=['\\begin{table}[htbp]','\\centering','\\small','\\caption{Dependence sensitivity of nominal 95\\% all-value coverage using phase-offset thinning. Values are phase mean [minimum, maximum].}','\\begin{tabular}{rrrr}','\\toprule','Horizon (min) & Stride (windows) & Phases & Coverage \\\\','\\midrule']
    for _,r in allv.sort_values(['horizon_minutes','stride_windows']).iterrows():
        lines.append(f"{int(r.horizon_minutes)} & {int(r.stride_windows)} & {int(r.n_phases)} & {100*r.coverage_phase_mean:.1f}\\% [{100*r.coverage_phase_min:.1f}, {100*r.coverage_phase_max:.1f}]\\% \\\\")
    lines += ['\\bottomrule','\\end{tabular}','\\label{tab:thinned_conformal}','\\end{table}']
    (rd/'thinned_conformal_summary.tex').write_text('\n'.join(lines),encoding='utf-8')

    # Raw-to-affine projection attribution
    graph_file=root/'data/processed/astlingen/full/model_data/graph_model_data.npz'
    with np.load(graph_file,allow_pickle=False) as g:
        stats={k:float(np.asarray(g[f'{k}_std']).reshape(-1)[0]) for k in ['volume','flow','source']}
    rows=[]
    for h in [15,30,60,120]:
        run=root/f'outputs/astlingen/multihorizon/horizon_{h:03d}min/seed_20260721/predictions'
        raw=load_npz(run/'unconstrained_gnn.npz')
        proj=load_npz(run/'unconstrained_posthoc_exact_projection.npz')
        row={'horizon_minutes':h}
        for v in ['volume','flow','source']:
            delta=proj[f'pred_{v}']-raw[f'pred_{v}']
            row[f'{v}_correction_rmse']=rmse(delta)
            row[f'{v}_correction_std_rmse']=rmse(delta/max(stats[v],1e-12))
            row[f'{v}_rmse_raw']=rmse(raw[f'pred_{v}']-raw[f'true_{v}'])
            row[f'{v}_rmse_projected']=rmse(proj[f'pred_{v}']-proj[f'true_{v}'])
        rows.append(row)
    corr=pd.DataFrame(rows)
    corr.to_csv(rd/'affine_projection_correction_summary.csv',index=False)
    lines=['\\begin{table}[htbp]','\\centering','\\scriptsize','\\caption{Raw-to-affine exact-projection correction attribution for the primary seed. Physical-unit corrections and training-standardized correction RMSEs are reported; source-prediction RMSE is shown before and after projection.}','\\resizebox{\\textwidth}{!}{%','\\begin{tabular}{rrrrrrrrr}','\\toprule','Horizon & Storage corr. & Flow corr. & Source corr. & Storage std. & Flow std. & Source std. & Source RMSE raw & Source RMSE exact \\\\','(min) & (m$^3$) & (m$^3$ s$^{-1}$) & (m$^3$ s$^{-1}$) & (SD) & (SD) & (SD) & (m$^3$ s$^{-1}$) & (m$^3$ s$^{-1}$) \\\\','\\midrule']
    for _,r in corr.iterrows():
        lines.append(f"{int(r.horizon_minutes)} & {r.volume_correction_rmse:.3g} & {r.flow_correction_rmse:.3g} & {r.source_correction_rmse:.3g} & {r.volume_correction_std_rmse:.3g} & {r.flow_correction_std_rmse:.3g} & {r.source_correction_std_rmse:.3g} & {r.source_rmse_raw:.3g} & {r.source_rmse_projected:.3g} \\\\")
    lines += ['\\bottomrule','\\end{tabular}%','}','\\label{tab:affine_corrections}','\\end{table}']
    (rd/'affine_projection_summary.tex').write_text('\n'.join(lines),encoding='utf-8')

    # Figure
    fig,ax=plt.subplots(figsize=(7.4,4.7),constrained_layout=True)
    for v,marker in [('volume','o'),('flow','s'),('source','^')]:
        ax.plot(corr.horizon_minutes,corr[f'{v}_correction_rmse'],marker=marker,label=v.capitalize())
    ax.set_yscale('log'); ax.set_xlabel('Forecast horizon (minutes)'); ax.set_ylabel('Raw-to-affine correction RMSE (physical units, log scale)')
    ax.grid(axis='y',alpha=.25); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False)
    fig.savefig(figs/'Supplementary_Figure_affine_correction_attribution.png',dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(figs/'Supplementary_Figure_affine_correction_attribution.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)

    # Copy generated thinning figure if present
    for ext in ['png','pdf']:
        src=root/f'outputs/astlingen/publication_upgrade/publication_figures/Figure_U6_thinned_conformal_sensitivity.{ext}'
        if src.is_file():
            (figs/f'Supplementary_Figure_thinned_conformal_sensitivity.{ext}').write_bytes(src.read_bytes())
    print({'status':'passed','thinned_rows':len(allv),'affine_rows':len(corr),'output':str(manuscript)})

if __name__=='__main__': main()
