from pathlib import Path
import sys,csv,json
import numpy as np,cv2
from PIL import Image,ImageOps,ImageDraw
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'code/perception'))
from build_clean_split import family_key
from dataset_utils import load_dataset,write_csv
D=load_dataset(repo/'data/laundry_symbols_detection/data.yaml');rows=list(csv.DictReader(open(repo/'results/dataset_audit/dataset_manifest.csv')));paths=[D.split_dirs[r['split']]/Path(r['image_id']).relative_to(r['split']+'/images') for r in rows];fams=np.array([family_key(r['source_key']) for r in rows]);hashes=[]
for p in paths:
 im=cv2.imread(str(p),0);im=cv2.resize(im,(32,32));hs=[]
 for flip in [False,True]:
  for k in range(4):
   a=np.rot90(np.fliplr(im) if flip else im,k).astype('float32');v=cv2.dct(a)[:8,:8].ravel()[1:];bits=v>np.median(v);hs.append(sum(int(b)<<i for i,b in enumerate(bits)))
 hashes.append(hs)
H=np.array(hashes,dtype=np.uint64);edges={}
for i in range(len(rows)):
 dist=np.bitwise_count(H^H[i,0]).min(1);matches=np.where((dist<=6)&(fams!=fams[i])&(np.arange(len(rows))>i))[0]
 for j in matches:
  key=tuple(sorted([fams[i],fams[j]]));d=int(dist[j])
  if key not in edges or d<edges[key]['distance']:edges[key]=dict(family_a=key[0],family_b=key[1],image_a=rows[i]['image_id'],image_b=rows[j]['image_id'],distance=d)
write_csv(repo/'results/near_family_candidates.csv',list(edges.values()),['family_a','family_b','image_a','image_b','distance'])
items=sorted(edges.values(),key=lambda r:r['distance']);print('Candidate family edges',len(items))
byid={r['image_id']:p for r,p in zip(rows,paths)}
for page in range(min(1,(len(items)+11)//12)):
 sheet=Image.new('RGB',(1000,6*200),'white');draw=ImageDraw.Draw(sheet)
 for k,r in enumerate(items[page*12:page*12+12]):
  x=(k%2)*500;y=(k//2)*200;draw.text((x,y),f"{page*12+k}: d={r['distance']} {r['family_a'][:25]} / {r['family_b'][:25]}",fill='black')
  for c,name in enumerate(['image_a','image_b']):
   with Image.open(byid[r[name]]) as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(240,175)),(x+c*250,y+20))
 sheet.save(repo/f'results/figures/integrity_review/near_families_{page+1}.jpg')
(repo/'results/near_family_candidates_ordered.json').write_text(json.dumps(items,indent=2))
