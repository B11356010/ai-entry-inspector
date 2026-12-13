#!/usr/bin/env python3
"""法規查核真實量化：以 ground_truth_real.csv 的 GT 標籤為輸入（非模型預測），
測 regulation_checker 規則命中率。預期規則依資料組別定義（見 expected()），
E 非食品預期不命中任何規則。多物品組類別含大量非食品/容器，預期規則不明確，故不納入。
這測的是「標籤正確時查核層能否命中」，不是端到端正確率，報告須照實寫。
輸出 results/regulation_real_results.csv 與 results/regulation_summary.json
"""
import csv, collections, json, pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
HERE=pathlib.Path(__file__).parent
from regulation_checker import check_regulations
def expected(r):
    g,l=r['group'],r['label_en']
    if g in ('A_plant','C_seeds_nuts'): return 'plant_products'
    if g=='B_meat_seafood': return 'seafood_products' if 'fish' in l else ('processed_foods' if 'noodles' in l else 'meat_products')
    if g=='D_processed': return 'processed_foods'
    if g=='E_nonfood': return ''
    if g=='food_ham_sausage': return 'meat_products'
    return None
def main():
    rows=list(csv.DictReader((HERE/'ground_truth_real.csv').open(encoding='utf-8')))
    uniq={}
    for r in rows: uniq[(r['image'],r['label_en'])]=r
    cases=[r for r in uniq.values() if expected(r) is not None]
    (HERE/'results').mkdir(exist_ok=True)
    summary={}
    outrows=[]
    for mode in ['en','zh','both']:
        ok=0; by=collections.defaultdict(lambda:[0,0])
        for r in cases:
            name=r['label_en'] if mode=='en' else (r['label_zh'] or r['label_en']) if mode=='zh' else f"{r['label_zh']} {r['label_en']}".strip()
            res=check_regulations(dict(name=name,ingredients='',origin='日本',quantity='1',purpose='個人自用'))
            ids=res.get('matched_rule_ids') or []; exp=expected(r)
            hit=(exp in ids) if exp else (len(ids)==0)
            ok+=hit; by[r['group']][0]+=hit; by[r['group']][1]+=1
            if mode=='both': outrows.append(dict(image=r['image'],group=r['group'],label_zh=r['label_zh'],label_en=r['label_en'],expected_rule=exp or '(none)',matched_rule_ids=';'.join(ids),status=res.get('status'),hit=int(hit)))
        summary[mode]=dict(n=len(cases),hits=ok,hit_rate=round(ok/len(cases),4),by_group={k:dict(hits=v[0],n=v[1],hit_rate=round(v[0]/v[1],4)) for k,v in sorted(by.items())})
        print(mode,summary[mode])
    with (HERE/'results/regulation_real_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(outrows[0])); w.writeheader(); w.writerows(outrows)
    (HERE/'results/regulation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
