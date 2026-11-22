#!/usr/bin/env python3
"""Reproducible one-vs-rest ROC / precision-recall analysis from saved test predictions.

No model training, threshold tuning, or test-set re-fitting is performed.
Uses the hard predictions for precision/recall/F1 and stored test probabilities for curves.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_fscore_support, roc_curve,
                             precision_recall_curve, roc_auc_score,
                             average_precision_score, accuracy_score)

CLASSES = [73, 80, 90, 100]


def read_checked_csv(path: Path, expected_split: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    required = {'y_true', 'y_pred', 'target', 'split', 'seed'} | {f'prob_class_{c}' for c in CLASSES}
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f'{path.name} missing: {sorted(missing)}')
    if not d['split'].eq(expected_split).all() or not d['target'].eq('valve').all():
        raise ValueError(f'Wrong target / split in {path.name}')
    if not d['seed'].eq(101).all():
        raise ValueError(f'Expected seed 101 in {path.name}')
    probs = d[[f'prob_class_{c}' for c in CLASSES]].to_numpy(float)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
        raise ValueError('Probabilities must be finite and sum to 1')
    if set(d.y_true.unique()) != set(CLASSES):
        raise ValueError('This figure requires all four Valve classes in the test set')
    return d


def per_class_metrics(data):
    frames, records = [], []
    for split, df in data.items():
        p, r, f, s = precision_recall_fscore_support(df.y_true, df.y_pred,
                                                     labels=CLASSES, zero_division=0)
        for cls, precision, recall, f1, support in zip(CLASSES, p, r, f, s):
            binary_true = (df.y_true.to_numpy() == cls).astype(int)
            scores = df[f'prob_class_{cls}'].to_numpy(float)
            row = dict(split=split, valve_class=cls, precision=precision, recall=recall,
                       f1=f1, support=int(support), test_prevalence=binary_true.mean(),
                       roc_auc=roc_auc_score(binary_true, scores),
                       average_precision=average_precision_score(binary_true, scores))
            records.append(row)
        frames.append(dict(split=split, test_n=len(df), accuracy=accuracy_score(df.y_true, df.y_pred)))
    return pd.DataFrame(records), pd.DataFrame(frames)


def plot_two(data, metrics, kind, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35), sharex=True, sharey=True)
    for ax, (split, df) in zip(axes, data.items()):
        for cls in CLASSES:
            b = (df.y_true.to_numpy() == cls).astype(int)
            scores = df[f'prob_class_{cls}'].to_numpy(float)
            stat = metrics[(metrics.split == split) & (metrics.valve_class == cls)].iloc[0]
            if kind == 'roc':
                xs, ys, _ = roc_curve(b, scores)
                legend = f'Class {cls}  AUC {stat.roc_auc:.3f}'
            else:
                ys, xs, _ = precision_recall_curve(b, scores)
                legend = f'Class {cls}  AP {stat.average_precision:.3f}'
            ax.plot(xs, ys, linewidth=1.65, label=legend)
        if kind == 'roc':
            ax.plot([0,1], [0,1], linestyle=':', linewidth=0.95, color='gray')
        ax.set(xlim=(0,1.02), ylim=(0,1.03), xlabel='False positive rate' if kind=='roc' else 'Recall')
        ax.set_title(('Random' if split=='random' else 'Run-based') + f' test  (n={len(df)})', fontsize=10.5)
        ax.legend(loc='lower right' if kind=='roc' else 'lower left',fontsize=7.8,
                  framealpha=0.93,handlelength=2)
        ax.grid(alpha=0.18)
    axes[0].set_ylabel('True positive rate' if kind=='roc' else 'Precision')
    fig.suptitle('Random Forest Valve: one-vs-rest '+('ROC' if kind=='roc' else 'precision–recall')+' (seed 101)',fontsize=11.5)
    fig.subplots_adjust(left=0.085,right=0.985,bottom=0.17,top=0.83,wspace=0.14)
    for ext in ['pdf','png']:
        fig.savefig(output.with_suffix('.'+ext),dpi=240, bbox_inches='tight')
    plt.close(fig)


def make_overview(data, metrics, path):
    fig, axarr = plt.subplots(2, 2, figsize=(8.0, 6.2))
    for col, (split, df) in enumerate(data.items()):
        for row, kind in enumerate(('roc','pr')):
            ax = axarr[row,col]
            for cls in CLASSES:
                b=(df.y_true.to_numpy()==cls).astype(int)
                probs=df[f'prob_class_{cls}'].to_numpy(float)
                stat=metrics[(metrics.split==split)&(metrics.valve_class==cls)].iloc[0]
                if kind=='roc':
                    xs,ys,_=roc_curve(b,probs)
                    lab=f'{cls}: AUC {stat.roc_auc:.3f}'
                else:
                    ys,xs,_=precision_recall_curve(b,probs)
                    lab=f'{cls}: AP {stat.average_precision:.3f}'
                ax.plot(xs,ys,linewidth=1.65,label=lab)
            if kind=='roc':
                ax.plot([0,1],[0,1],':',linewidth=1,color='gray')
            ax.set_xlim(0,1.02);ax.set_ylim(0,1.03)
            ax.set_title(f"({'a' if row==0 and col==0 else 'b' if row==0 else 'c' if col==0 else 'd'}) {('Random' if split=='random' else 'Run-based')} — {('ROC' if kind=='roc' else 'Precision–Recall')} (n={len(df)})",fontsize=9.8)
            ax.set_xlabel('False positive rate' if kind=='roc' else 'Recall')
            ax.set_ylabel('True positive rate' if kind=='roc' else 'Precision')
            ax.legend(fontsize=7.7,loc='lower right' if kind=='roc' else 'lower left',framealpha=0.96)
            ax.grid(alpha=.16)
    fig.subplots_adjust(left=.07,right=.98,top=.92,bottom=.07,wspace=.19,hspace=.40)
    fig.suptitle('Random Forest Valve — test probabilities (seed 101)',fontsize=12.3)
    for ext in ['pdf','png']:
        fig.savefig(path.with_suffix('.'+ext),dpi=240,bbox_inches='tight')
    plt.close(fig)


def write_tex(metrics: pd.DataFrame, path: Path):
    rows=[]
    for split in ('random','run'):
        for c in CLASSES:
            q=metrics[(metrics.split==split)&(metrics.valve_class==c)].iloc[0]
            label=('Random' if split=='random' else 'Run-based') if c==73 else ''
            rows.append(f'{label} & {c} & {q.precision:.3f} & {q.recall:.3f} & {q.f1:.3f} & {int(q.support)} \\\\')
        if split=='random':rows.append(r'\midrule')
    tex=r'''% Add to main.tex near the discussion of the Valve confusion matrices.
% Requires \usepackage{booktabs} (already in the IEEE project).
\begin{table}[t]
\centering
\caption{Per-class Valve test results for Random Forest (seed 101).}
\label{tab:valve_perclass}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{llrrrr}
\toprule
Split & Class & Precision & Recall & F1 & $n$ \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular}
\end{table}
'''
    path.write_text(tex,encoding='utf8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--random',type=Path,default=Path('rf_valve_random_seed101.csv'))
    p.add_argument('--run',type=Path,default=Path('rf_valve_run_seed101.csv'))
    p.add_argument('--outdir',type=Path,default=Path('out'))
    args=p.parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    data={'random':read_checked_csv(args.random,'random'), 'run':read_checked_csv(args.run,'run')}
    metrics, summary=per_class_metrics(data)
    metrics.to_csv(args.outdir/'rf_valve_per_class_metrics_seed101.csv',index=False)
    summary.to_csv(args.outdir/'rf_valve_test_summary_seed101.csv',index=False)
    plot_two(data,metrics,'roc',args.outdir/'rf_valve_roc_seed101')
    plot_two(data,metrics,'pr',args.outdir/'rf_valve_precision_recall_seed101')
    make_overview(data,metrics,args.outdir/'rf_valve_roc_pr_overview_seed101')
    write_tex(metrics,args.outdir/'table_rf_valve_per_class_seed101.tex')
    (args.outdir/'audit.json').write_text(json.dumps({
        'method':'one-vs-rest', 'model':'RandomForest', 'target':'valve', 'seed':101,
        'splits':{split:{'n':int(len(df)),'classes':sorted(map(int,df.y_true.unique())),'probability_columns':[f'prob_class_{c}' for c in CLASSES]} for split,df in data.items()},
        'notes':['ROC uses probabilities; precision/recall/F1 table uses saved y_pred; no retraining.',
                 'Curves compare different held-out test sets; they do not isolate a causal leakage effect.',
                 'Average precision depends on the class frequency in each respective test set.']},indent=2))
    print(metrics.round(3).to_string(index=False));print(summary.to_string(index=False))

if __name__=='__main__':main()
