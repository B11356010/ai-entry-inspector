#!/usr/bin/env python3
"""在有 GPU 的機器（使用者 RTX 4050 / Colab）一鍵跑偵測+OCR 量化評估，支援 cache/resume。
用法（專案根目錄，先 pip install -r requirements.txt）:
  python tests/quantitative_evaluation/prepare_dataset.py
  python tests/quantitative_evaluation/run_batch_evaluation.py --thresholds 0.15 0.25 0.35
  python tests/quantitative_evaluation/run_batch_evaluation.py --thresholds 0.25 --limit 20 --no-vlm   # 快速小樣本
  python tests/quantitative_evaluation/run_batch_evaluation.py --ocr --limit 20
輸出 results/predictions_thr0.25.json（每圖 detections 正規化座標+seconds）、
results/score_thr*.json（IoU>=0.5，類別層級與精確標籤層級 P/R/F1）、results/ocr_predictions_real.csv。
已跑過的圖會跳過（cache 檔存在即 resume），刪 cache 可重跑。
注意：多物品 GT 128 類與模型候選標籤不完全對齊，精確標籤分數會偏低屬實；類別層級較能反映入境查核用途，報告兩者都列並說明。
"""
import argparse, csv, io, json, pathlib, sys, time, zipfile, collections
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
HERE=pathlib.Path(__file__).parent; RESULTS=HERE/'results'
def load_gt():
    rows=list(csv.DictReader((HERE/'ground_truth_real.csv').open(encoding='utf-8')))
    by=collections.defaultdict(list)
    for r in rows: by[r['image']].append(r)
    return rows,by
def open_image(ref):
    from PIL import Image
    zp,name=ref.split(':',1)
    with zipfile.ZipFile(ROOT/'data'/zp) as z: data=z.read(name)
    return Image.open(io.BytesIO(data)).convert('RGB')
def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1); ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0
def category(label):
    try:
        from label_map import category_of; return category_of(label)
    except Exception: return 'unknown'
def score(gt_by,preds,mode):
    tp=fp=fn=0; per=collections.defaultdict(lambda:[0,0,0])
    for img,gts in gt_by.items():
        gts=[g for g in gts if g['x1']!='']
        if not gts: continue
        ps=preds.get(img,{}).get('detections',[])
        used=[False]*len(ps)
        for g in gts:
            gb=[float(g[k]) for k in ('x1','y1','x2','y2')]
            gl=category(g['label_en']) if mode=='category' else g['label_en'].lower()
            best=-1;bestiou=0.5
            for i,p in enumerate(ps):
                if used[i]: continue
                pl=p.get('category') if mode=='category' else str(p.get('label','')).lower()
                if pl!=gl: continue
                v=iou(gb,p['box_norm'])
                if v>=bestiou: best,bestiou=i,v
            if best>=0: used[best]=True; tp+=1; per[gl][0]+=1
            else: fn+=1; per[gl][2]+=1
        for i,p in enumerate(ps):
            if not used[i]:
                fp+=1; pl=p.get('category') if mode=='category' else str(p.get('label','')).lower(); per[pl][1]+=1
    def prf(t,f,n):
        P=t/(t+f) if t+f else 0; R=t/(t+n) if t+n else 0; F=2*P*R/(P+R) if P+R else 0
        return dict(tp=t,fp=f,fn=n,precision=round(P,4),recall=round(R,4),f1=round(F,4))
    return dict(overall=prf(tp,fp,fn),per_label={k:prf(*v) for k,v in sorted(per.items())})
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--thresholds',nargs='+',type=float,default=[0.25])
    ap.add_argument('--limit',type=int,default=0); ap.add_argument('--no-vlm',action='store_true')
    ap.add_argument('--ocr',action='store_true'); ap.add_argument('--groups',nargs='*',default=None)
    a=ap.parse_args(); RESULTS.mkdir(exist_ok=True)
    rows,gt_by=load_gt()
    images=sorted(gt_by)
    if a.groups: images=[i for i in images if gt_by[i][0]['group'] in a.groups]
    if a.limit: images=images[:a.limit]
    if a.ocr:
        from ocr_model import recognize_text,get_full_text
        out=RESULTS/'ocr_predictions_real.csv'; done=set()
        if out.exists(): done={r['image'] for r in csv.DictReader(out.open(encoding='utf-8'))}
        with out.open('a',newline='',encoding='utf-8') as f:
            w=csv.writer(f)
            if not done: w.writerow(['image','group','ocr_text','mean_confidence','n_lines','seconds'])
            for ref in images:
                if ref in done: continue
                t=time.time(); lines,_=recognize_text(open_image(ref))
                conf=sum(x['score'] for x in lines)/len(lines) if lines else 0
                w.writerow([ref,gt_by[ref][0]['group'],get_full_text(lines).replace('\n',' | '),round(conf,4),len(lines),round(time.time()-t,3)]); f.flush()
                print('OCR',ref,len(lines))
        print('OCR done ->',out,'注意: 無標籤全文 GT 時只能報辨識行數/信心/耗時，CER 需人工填 ocr_ground_truth.csv')
        return
    from image_model import detect_objects
    for thr in a.thresholds:
        cache=RESULTS/f'predictions_thr{thr:.2f}{"_novlm" if a.no_vlm else ""}.json'
        preds=json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else {}
        for ref in images:
            if ref in preds: continue
            img=open_image(ref); t=time.time()
            try: dets,_=detect_objects(img,detection_threshold=thr,use_vlm=not a.no_vlm)
            except TypeError: dets,_=detect_objects(img)
            for d in dets:
                b=d['box']; d['box_norm']=[b[0]/img.width,b[1]/img.height,b[2]/img.width,b[3]/img.height]
                d.setdefault('category',category(d.get('label','')))
            preds[ref]=dict(detections=dets,seconds=round(time.time()-t,3))
            cache.write_text(json.dumps(preds,ensure_ascii=False),encoding='utf-8')
            print(thr,ref,len(dets),preds[ref]['seconds'],'s')
        sub={k:gt_by[k] for k in images}
        res=dict(threshold=thr,use_vlm=not a.no_vlm,n_images=len(images),
                 mean_seconds=round(sum(preds[i]['seconds'] for i in images if i in preds)/max(1,len(images)),3),
                 category_level=score(sub,preds,'category'),exact_label_level=score(sub,preds,'exact'))
        (RESULTS/f'score_thr{thr:.2f}{"_novlm" if a.no_vlm else ""}.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(res,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
