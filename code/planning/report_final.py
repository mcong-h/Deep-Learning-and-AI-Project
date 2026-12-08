"""Paired panel bootstrap, safety/efficiency figures and traceable examples."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .final_experiment import COUNT_FIELDS, ENDPOINTS, RISK_METHODS, write_rows

LABEL = {'hard':'Hard threshold', 'selective':'Selective', 'raw':'Raw risk',
         'calibrated':'Calibrated risk', 'oracle':'Oracle', 'prevalence':'Prevalence only'}
COLORS = {'hard':'#626A73', 'selective':'#7F4589', 'raw':'#CF621C',
          'calibrated':'#15669C', 'oracle':'#208263', 'prevalence':'#A38B28'}


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def ratios(totals):
    result = {}
    for metric, (num, den, unit) in ENDPOINTS.items():
        a = totals[..., COUNT_FIELDS.index(num)]
        b = totals[..., COUNT_FIELDS.index(den)]
        result[metric] = np.divide(a * unit, b, out=np.full(a.shape, np.nan), where=b > 0)
    return result


def interval(values):
    valid = values[np.isfinite(values)]
    return tuple(np.percentile(valid, [2.5, 97.5])) if len(valid) else ('','')


def aggregate(rows):
    panels = defaultdict(lambda: np.zeros((8, len(COUNT_FIELDS))))
    main_tau = {float(r['tolerance']) for r in rows if int(r['main'])}
    if len(main_tau) != 1:
        raise ValueError('Missing unique main tolerance')
    tau = main_tau.pop()
    for r in rows:
        panels[r['method'],float(r['tolerance'])][int(r['panel'])] += [float(r[c]) for c in COUNT_FIELDS]
    draws = np.random.default_rng(17171).integers(0,8,(5000,8))
    obs, boot, summary, cis = {}, {}, [], []
    for key, data in panels.items():
        m,t = key
        if np.any(data[:,COUNT_FIELDS.index('baskets')] == 0):
            raise ValueError('Missing panel')
        totals = data.sum(axis=0)
        obs[key],boot[key] = ratios(totals),ratios(data[draws].sum(axis=1))
        summary.append(dict(method=m,tolerance=t,main=int(t==tau),**dict(zip(COUNT_FIELDS,totals)),**obs[key]))
        for name, val in obs[key].items():
            lo,hi = interval(boot[key][name])
            cis.append(dict(method=m,tolerance=t,reference='absolute',metric=name,estimate=val,low95=lo,high95=hi))
    for method in LABEL:
        for ref in ('oracle','raw','hard'):
            if ref == method:
                continue
            for name, val in obs[method,tau].items():
                diff = val-obs[ref,tau][name]
                lo,hi = interval(boot[method,tau][name]-boot[ref,tau][name])
                cis.append(dict(method=method,tolerance=tau,reference=ref,metric=name,estimate=diff,low95=lo,high95=hi))
    return sorted(summary,key=lambda r:(list(LABEL).index(r['method']),r['tolerance'])),cis


def figures(out, summary, cis):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.bbox':'tight','figure.facecolor':'white'})
    methods=list(LABEL)
    main={r['method']:r for r in summary if r['main']}
    ci={(r['method'],r['metric']):r for r in cis if r['reference']=='absolute' and r['tolerance']==main[r['method']]['tolerance']}
    fig, axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True,constrained_layout=True)
    for ax, metric, title in zip(axes,['violation_pct','loads_per_basket','manual_review_pct'],
                                 ['Unsafe washes','Machine loads','Manual review']):
        ax.set_title(title,loc='left',fontweight='bold')
        for i,m in enumerate(methods):
            val=main[m][metric]; r=ci[m,metric]
            ax.plot([r['low95'],r['high95']],[i,i],lw=2,color=COLORS[m])
            ax.scatter(val,i,color=COLORS[m],s=45,zorder=3)
        ax.set(xlim=(0,None),xlabel='Loads per basket' if metric=='loads_per_basket' else '% of all garments')
        ax.grid(axis='x',alpha=.18)
    axes[0].set_yticks(range(len(methods)),[LABEL[m] for m in methods]);axes[0].invert_yaxis()
    fig.suptitle('Held-out planning at the validation-selected operating point',fontweight='bold')
    for ext in ('pdf','png'): fig.savefig(out/f'planning_comparison.{ext}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.0),constrained_layout=True)
    for m in RISK_METHODS:
        data=sorted((r for r in summary if r['method']==m),key=lambda x:x['tolerance'])
        for ax,x,axislabel in zip(axes,['loads_per_basket','manual_review_pct'],['Machine loads per basket','Manual review (% of all garments)']):
            ax.plot([r[x] for r in data],[r['violation_pct'] for r in data],color=COLORS[m],marker='o',
                    ms=4,alpha=.9,label=LABEL[m])
            ax.scatter(main[m][x],main[m]['violation_pct'],marker='s',facecolors='white',edgecolors=COLORS[m],s=60,zorder=5)
            ax.set(xlabel=axislabel,ylabel='Unsafe washes (% of all garments)')
            ax.grid(alpha=.18)
    axes[0].legend(frameon=False)
    fig.suptitle('Safety and workload across seven prespecified risk tolerances',fontweight='bold')
    fig.supxlabel('Squares mark the validation-selected tolerance.',fontsize=9)
    for ext in ('pdf','png'): fig.savefig(out/f'safety_efficiency.{ext}',dpi=220)
    plt.close(fig)


def presentation_table(out, summary):
    rows = [r for r in summary if r['main']]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis('off')
    ax.set_title('Held-out machine washing and manual review', loc='left', fontsize=17, weight='bold')
    cols = ['Planning method', 'Unsafe / presented', 'Loads / basket', 'Manual review', 'Safely washed']
    data = [[LABEL[r['method']], f"{int(r['unsafe'])} ({r['violation_pct']:.2f}%)",
             f"{r['loads_per_basket']:.2f}", f"{r['manual_review_pct']:.1f}%",
             f"{r['safe_completion_pct']:.1f}%"] for r in rows]
    table = ax.table(cellText=data, colLabels=cols, loc='center', cellLoc='center',
                     colWidths=[.22,.22,.17,.18,.18], bbox=[0,.18,1,.73])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i,j), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#203644' if i==0 else ('#eef4f6' if i%2 else 'white'))
        if i==0: cell.get_text().set(color='white', weight='bold')
        elif j==0: cell.get_text().set(ha='left', weight='bold')
    ax.text(0,.06,'809 images · 39 source groups · 216 simulated baskets · 2,427 presentations',
            transform=ax.transAxes,fontsize=10)
    ax.text(0,-.01,'Garment percentages include all presented items. Reviewed items remain unresolved.',
            transform=ax.transAxes,fontsize=10)
    for ext in ('pdf','png'): fig.savefig(out/f'planning_table.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def examples(out, table):
    keys = defaultdict(dict)
    for r in read(out/'main_decisions.csv'):
        keys[r['basket'],r['image_id']][r['method']]=r
    data = {(r['basket'],r['image_id']):r for r in read(out/'scenario_manifest.csv')}
    study={'30C','40C','DN_bleach','DN_wash','hand_wash'}
    symbols=defaultdict(dict)
    for r in read(table):
        if r['class_name'] in study:
            symbols[r['image_id']][r['class_name']]=r
    chosen={}
    for (b,i), d in sorted(keys.items()):
        raw,cal=d['raw'],d['calibrated']
        if raw['action'] != 'wash' or cal['action'] != 'wash':
            cat = 'different_review_decision' if cal['action'] != raw['action'] else 'both_review'
        else:
            cat={('1','0'):'raw_unsafe_calibrated_safe',('0','1'):'raw_safe_calibrated_unsafe',
                 ('1','1'):'both_unsafe',('0','0'):'both_safe'}[raw['violation'],cal['violation']]
        if cat in chosen: continue
        context=data[b,i]; record=dict(category=cat,basket=b,image_id=i,source=context['allocation_group_id'],
                                      material=context['material'],color=context['color'],preferred_temp=context['preferred_temp'],
                                      prefer_bleach=context['prefer_bleach'])
        context=symbols[i]
        record['true_study_symbols']='|'.join(sorted(k for k,r in context.items() if r['y']=='1'))
        for k,r in sorted(context.items()):
            record[k+'_raw']=r['score'];record[k+'_selected']=r['selected_score']
        for m in ('raw','calibrated','oracle'):
            for field in ('action','temperature','bleach','breached_symbols','review_reason'):record[m+'_'+field]=d[m][field]
        chosen[cat]=record
    return list(chosen.values())


def program_use(out):
    rows = read(out/'main_decisions.csv')
    result = []
    for method in LABEL:
        used = [r for r in rows if r['method']==method and r['action']=='wash']
        for temp in (30,40,50):
            for bleach in (0,1):
                group = [r for r in used if int(r['temperature'])==temp and int(r['bleach'])==bleach]
                result.append(dict(method=method,temperature=temp,bleach=bleach,washed=len(group),
                                   unsafe=sum(int(r['violation']) for r in group),
                                   temperature_breaches=sum(bool({'30C','40C'} & set(r['breached_symbols'].split('|'))) for r in group),
                                   exclusion_breaches=sum(bool({'DN_wash','hand_wash'} & set(r['breached_symbols'].split('|'))) for r in group)))
    return result


def report(out, table):
    rows=read(out/'basket_results.csv')
    summary,cis=aggregate(rows)
    write_rows(out/'planning_summary.csv',summary)
    write_rows(out/'paired_intervals.csv',cis)
    write_rows(out/'main_comparison.csv',[r for r in summary if r['main']])
    write_rows(out/'decision_examples.csv',examples(out,table))
    write_rows(out/'program_use.csv',program_use(out))
    figures(out,summary,cis)
    presentation_table(out,summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--test-table',type=Path,required=True)
    args=p.parse_args();report(args.output,args.test_table)
