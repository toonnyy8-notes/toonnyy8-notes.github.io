import re,json,urllib.request,time,os,html
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SRC=[('ai-research-topic-papers.md','raymin-notes'),('diffusion-channels-papers.md','raymin-notes'),('waiting-to-read-papers.md','toonnyy8-notes'),('pdf-library-papers.md','toonnyy8-notes')]
AX=re.compile(r'(?:arxiv\.org/(?:abs|pdf|html)/|alphaxiv\.org/(?:abs|overview)/|huggingface\.co/papers/)(\d{4}\.\d{4,5})')
papers={};order=[]
# Same paper listed under a project/OpenReview URL and an arXiv URL: map the former onto the arXiv key.
SAME={'https://dream-rsi.com':'2609.14858','https://aakaran.github.io/finetuning_with_sampling':'2610.02140','https://openreview.net/forum?id=kqmucDKVcU':'2403.13117'}
for fn,br in SRC:
  cat=None;sub=None
  for line in open(fn).read().split('## 二')[0].splitlines():
    m=re.match(r'^(\d+)\.\s+(.*)',line)
    if m: cat=re.sub(r'[\[\]]','',m.group(2)).strip(); continue
    m=re.match(r'^\s*-\s+\[(.+?)\]\((\S+?)\)(.*)',line)
    if not m: continue
    title,url,note=m.groups()
    a=AX.search(url); key=a.group(1) if a else url.split('#')[0].rstrip('/')
    if key in SAME: key=SAME[key]; url=f'https://arxiv.org/abs/{key}'; a=AX.search(url)
    if key in papers:
      p=papers[key]; s=f'{fn} ({br})'
      if s not in p['sources']: p['sources'].append(s)
      if cat not in p['cats']: p['cats'].append(cat)
      continue
    papers[key]={'key':key,'title':title.strip(),'url':url,'arxiv':a.group(1) if a else None,'sources':[f'{fn} ({br})'],'cats':[cat],'note':note.strip('（）() ')}
    order.append(key)
ids=[papers[k]['arxiv'] for k in order if papers[k]['arxiv']]
# Reuse metadata from the previous run; only fetch ids we don't have yet.
meta={}
if os.path.exists('papers_raw.json'):
  for p in json.load(open('papers_raw.json')):
    if p.get('arxiv') and p.get('abstract'): meta[p['arxiv']]={k:p[k] for k in ('authors','year','abstract')}
need=[i for i in ids if i not in meta]
def abs_page(aid):
  # Fallback when export.arxiv.org refuses us: the abs page carries the same fields as citation_* meta tags.
  h=urllib.request.urlopen(urllib.request.Request(f'https://arxiv.org/abs/{aid}',headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read().decode()
  tag=lambda k:[html.unescape(x) for x in re.findall(f'<meta name="citation_{k}" content="([^"]*)"',h)]
  au=[' '.join(reversed(a.split(', ',1))) for a in tag('author')]
  return {'authors':au,'year':(tag('date') or [''])[0][:4],'abstract':' '.join((tag('abstract') or [''])[0].split())}
for i in range(0,len(need),50):
  q=','.join(need[i:i+50])
  try:
    t=urllib.request.urlopen(f'https://export.arxiv.org/api/query?id_list={q}&max_results=60',timeout=120).read().decode()
  except Exception as e:
    print('arXiv API failed (',e,') -> abs pages')
    for aid in need[i:i+50]:
      try: meta[aid]=abs_page(aid)
      except Exception as e2: print(' abs page failed',aid,e2)
      time.sleep(3)
    continue
  for e in t.split('<entry>')[1:]:
    aid=re.sub(r'v\d+$','',re.search(r'<id>(.*?)</id>',e).group(1).split('/abs/')[-1])
    g=lambda k:' '.join(re.search(f'<{k}>(.*?)</{k}>',e,re.S).group(1).split())
    meta[aid]={'authors':re.findall(r'<name>(.*?)</name>',e),'year':g('published')[:4],'abstract':g('summary')}
  time.sleep(3)
out=[]
for k in order:
  p=papers[k]; m=meta.get(p['arxiv'] or '',{})
  p.update(authors=m.get('authors',[]),year=m.get('year',''),abstract=m.get('abstract',''))
  out.append(p)
json.dump(out,open('papers_raw.json','w'),ensure_ascii=False,indent=1)
print(len(out),'papers;',len(ids),'arxiv;',len(meta),'meta')
