from pathlib import Path
import sys,csv,json
import numpy as np,cv2
from PIL import Image,ImageOps,ImageDraw
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'code/perception'))
from build_clean_split import family_key
from dataset_utils import load_dataset,write_csv
D=load_dataset(repo/'data/laundry_symbols_detection/data.yaml');rows=list(csv.DictReader(open(repo/'results/dataset_audit/dataset_manifest.csv')));paths=[D.split_dirs[r['split']]/Path(r['image_id']).relative_to(r['split']+'/images') for r in rows];fams=np.array([family_key(r['source_key']) for r in rows]);hashes=[]
items=json.load(open(repo/'results/near_family_candidates_ordered.json'));byid={r['image_id']:p for r,p in zip(rows,paths)};orb=cv2.ORB_create(nfeatures=1500);cache={};matcher=cv2.BFMatcher(cv2.NORM_HAMMING);accepted=[]
def features(i):
 if i not in cache:cache[i]=orb.detectAndCompute(cv2.imread(str(byid[i]),0),None)
 return cache[i]
for idx,r in enumerate(items):
 k1,d1=features(r['image_a']);k2,d2=features(r['image_b']);reason='insufficient_features';n=0;ratio=0
 if d1 is not None and d2 is not None and len(d1)>20 and len(d2)>20:
  matches=matcher.knnMatch(d1,d2,k=2);good=[a for pair in matches if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
  if len(good)>=20:
   a=np.float32([k1[m.queryIdx].pt for m in good]);b=np.float32([k2[m.trainIdx].pt for m in good]);H,mask=cv2.findHomography(a,b,cv2.RANSAC,5)
   if mask is not None:
    m=mask.ravel().astype(bool);n=int(m.sum());ratio=n/len(good);span=min(np.ptp(a[m],axis=0).min(),np.ptp(b[m],axis=0).min())/640 if n else 0
    if n>=20 and ratio>=.5 and span>=.15:r=dict(r,inliers=n,inlier_ratio=ratio,span=span);accepted.append(r)
write_csv(repo/'results/verified_near_family_links.csv',accepted,['family_a','family_b','image_a','image_b','distance','inliers','inlier_ratio','span'])
print('Geometrically verified',len(accepted))
for page in range((len(accepted)+11)//12):
 sheet=Image.new('RGB',(1000,1200),'white');draw=ImageDraw.Draw(sheet)
 for k,r in enumerate(accepted[page*12:page*12+12]):
  x=(k%2)*500;y=(k//2)*200;draw.text((x,y),f"{page*12+k}: {r['family_a'][:28]} / {r['family_b'][:28]}",fill='black')
  for c,name in enumerate(['image_a','image_b']):
   with Image.open(byid[r[name]]) as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(240,175)),(x+c*250,y+20))
 sheet.save(repo/f'results/figures/integrity_review/verified_pairs_{page+1}.jpg')
