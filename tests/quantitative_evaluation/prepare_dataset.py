#!/usr/bin/env python3
"""從 data/*.zip 抽出真實 ground truth（YOLO 標註），不解壓圖片到 repo。
輸出 ground_truth_real.csv：每列一個框，座標為正規化 x1,y1,x2,y2 (0-1)。
A-E：標註 txt 在 *-標註照片/，classes.txt 為中文類別；圖片以去名稱版為準避免檔名洩漏答案，
但標註檔名是原始命名，故以標註檔名對應原始命名圖片，並記錄 anonymized 對照若可由順序推得則不猜。
實際做法：image 欄位記 zip 內原始命名圖片路徑，評估批次腳本直接從 zip 讀圖。
多物品：標註多物品.zip 的 01_已統一標註_多物品/images+labels，classes.txt 英文 128 類。
food_dataset：ham/sausage 各15，無框，僅圖片級標籤（box 空）。
"""
import csv, zipfile, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[2]
ZH_EN = {'蘋果':'apple','香蕉':'banana','柳橙':'orange','奇異果':'kiwi','梨子':'pear','胡蘿蔔':'carrot','小黃瓜':'cucumber','茄子':'eggplant','洋蔥':'onion','甜椒':'bell pepper',
'加工豬肉':'processed pork','加工牛肉':'processed beef','加工魚肉':'processed fish','加工火雞肉':'processed turkey','加工混合肉（豬肉與牛肉）':'processed mixed meat','生鮮雞肉':'raw chicken','素香腸':'vegetarian sausage','雞肉口味泡麵（是否含肉未確認）':'chicken instant noodles',
'食用種子':'seeds','堅果':'nuts','乾穀物':'dry grains','餅乾與脆餅':'cookies','糖果與巧克力':'candy','鹹味脆片':'chips','抹醬與調味品':'sauce','果蔬飲料':'juice','非食品':'non-food'}
GROUP = {'A蔬菜水果類.zip':'A_plant','B肉類、海鮮加工食品.zip':'B_meat_seafood','C種子堅果農產品.zip':'C_seeds_nuts','D一般加工食品.zip':'D_processed','E非食品對照組.zip':'E_nonfood','標註多物品.zip':'multi','food_dataset.zip':'food_ham_sausage'}
def yolo_to_xyxy(cx,cy,w,h): return [max(0,cx-w/2),max(0,cy-h/2),min(1,cx+w/2),min(1,cy+h/2)]
def main():
    rows=[]
    for zp in sorted((ROOT/'data').glob('*.zip')):
        group=GROUP.get(zp.name)
        if not group: continue
        z=zipfile.ZipFile(zp); names=z.namelist()
        classes=[]
        for n in names:
            if n.endswith('classes.txt'):
                classes=z.read(n).decode('utf-8-sig',errors='ignore').splitlines()
        if zp.name=='food_dataset.zip':
            for n in names:
                if n.lower().endswith('.jpg'):
                    lab=n.split('/')[-2]
                    rows.append(dict(image=f"{zp.name}:{n}",group=group,label_zh='',label_en=lab,x1='',y1='',x2='',y2=''))
            continue
        for n in names:
            if not n.endswith('.txt') or 'classes' in n or '來源' in n or '說明' in n: continue
            stem=pathlib.Path(n).stem
            # 對應圖片：同名 jpg（A 的 FV001 在去名稱/原始命名皆有；多物品在 images/）
            cand=[x for x in names if x.lower().endswith('.jpg') and pathlib.Path(x).stem==stem]
            img=cand[0] if cand else ''
            for line in z.read(n).decode('utf-8-sig',errors='ignore').splitlines():
                p=line.split()
                if len(p)!=5 or not p[0].isdigit(): continue
                cls=classes[int(p[0])] if int(p[0])<len(classes) else p[0]
                box=yolo_to_xyxy(*map(float,p[1:]))
                rows.append(dict(image=f"{zp.name}:{img}",group=group,label_zh=cls if any('\u4e00'<=c<='\u9fff' for c in cls) else '',label_en=ZH_EN.get(cls,cls),x1=round(box[0],6),y1=round(box[1],6),x2=round(box[2],6),y2=round(box[3],6)))
    out=pathlib.Path(__file__).parent/'ground_truth_real.csv'
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['image','group','label_zh','label_en','x1','y1','x2','y2']); w.writeheader(); w.writerows(rows)
    print('rows(boxes/image-labels)',len(rows))
    print('unique images',len(set(r['image'] for r in rows)))
    for g,c in sorted(collections.Counter(r['group'] for r in rows).items()):
        imgs=len(set(r['image'] for r in rows if r['group']==g)); print(g,'images',imgs,'rows',c)
    print(out)
if __name__=='__main__': main()
