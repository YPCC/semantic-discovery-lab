import os, json, re, time, threading, urllib.request, urllib.parse
from pathlib import Path
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rdflib import Graph, Namespace, URIRef, Literal, RDF
from rdflib.namespace import DCTERMS, SKOS, PROV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ROOT=Path(__file__).parent
EX=Namespace('https://example.org/knowledge/')
ENDPOINT=os.getenv('GRAPHDB_ENDPOINT','').strip()
LOCK=threading.RLock()
g=Graph(); g.parse(ROOT/'knowledge.ttl',format='turtle')
if (ROOT/'annotations.ttl').exists(): g.parse(ROOT/'annotations.ttl',format='turtle')
MODEL=None
if os.getenv('EMBEDDING_MODEL'):
    from sentence_transformers import SentenceTransformer
    MODEL=SentenceTransformer(os.environ['EMBEDDING_MODEL'])
PREFIX='PREFIX ex: <https://example.org/knowledge/> PREFIX skos: <http://www.w3.org/2004/02/skos/core#> PREFIX dct: <http://purl.org/dc/terms/> PREFIX prov: <http://www.w3.org/ns/prov#> '
def select(q):
    q=PREFIX+q
    if ENDPOINT:
        req=urllib.request.Request(ENDPOINT,data=urllib.parse.urlencode({'query':q}).encode(),headers={'Accept':'application/sparql-results+json'})
        with urllib.request.urlopen(req,timeout=15) as r: return [{k:v['value'] for k,v in row.items()} for row in json.load(r)['results']['bindings']]
    with LOCK: return [{str(k):str(v) for k,v in row.asdict().items()} for row in g.query(q)]
def short(x):return x.rsplit('/',1)[-1].rsplit('#',1)[-1]
def snapshot():
    cs=select('SELECT ?id ?label ?alias WHERE {?id a skos:Concept; skos:prefLabel ?label. OPTIONAL {?id skos:altLabel ?alias}}')
    concepts={}
    for r in cs:
        c=concepts.setdefault(r['id'],{'id':r['id'],'label':r['label'],'aliases':[],'kind':'concept'})
        if 'alias' in r:c['aliases'].append(r['alias'])
    aa=select('SELECT ?id ?title ?body ?privacy ?kind WHERE {?id a ex:KnowledgeAsset; a ?kind; dct:title ?title; ex:body ?body; ex:privacyMode ?privacy. FILTER(?kind != ex:KnowledgeAsset)}')
    assets={r['id']:{**r,'label':r['title'],'kind':short(r['kind'])} for r in aa}
    edges=select('SELECT ?s ?p ?o WHERE {?s ?p ?o. VALUES ?p {skos:broader skos:related dct:subject ex:implements ex:usesTool dct:hasPart}}')
    return concepts,assets,[{**e,'rel':short(e['p'])} for e in edges if e['s'] in concepts|assets and e['o'] in concepts|assets]
def match(text,cs):
    text=text.lower(); hits=[]
    for c in cs.values():
        labels=[c['label']]+c['aliases']
        found=[l for l in labels if re.search(r'(?<!\w)'+re.escape(l.lower())+r'(?!\w)',text)]
        if found:hits.append({'id':c['id'],'label':c['label'],'evidence':max(found,key=len)})
    return hits
def search(q,limit=4):
    start=time.perf_counter(); cs,assets,edges=snapshot(); hits=match(q,cs); seeds=[h['id'] for h in hits]
    vals=list(assets.values()); texts=[a['title']+' '+a['body'] for a in vals]
    if MODEL is not None:
        vec=MODEL.encode([q]+texts,normalize_embeddings=True); scores=cosine_similarity(vec[:1],vec[1:])[0]
    else:
        vec=TfidfVectorizer(ngram_range=(1,2),stop_words='english').fit_transform([q]+texts); scores=cosine_similarity(vec[:1],vec[1:])[0]
    score={a['id']:float(s) for a,s in zip(vals,scores)}
    base=sorted(vals,key=lambda a:score[a['id']],reverse=True)[:limit]
    base=[{**a,'score':round(score[a['id']],4)} for a in base if score[a['id']]>0]
    # Traverse explicit typed edges only: concept expansion (up to two constrained hops), then asset links (up to two hops).
    adj={}
    for e in edges:
        s,o,r=e['s'],e['o'],e['rel']
        if r in ('broader','related'):
            adj.setdefault(s,[]).append((o,r)); adj.setdefault(o,[]).append((s,'narrower' if r=='broader' else 'related'))
        elif r in ('subject','implements'):
            adj.setdefault(o,[]).append((s,'subject of' if r=='subject' else 'implemented by'))
        elif r in ('hasPart','usesTool'):adj.setdefault(s,[]).append((o,r))
    paths={}; queue=deque((s,[{'id':s,'label':cs[s]['label'],'via':''}],0,0) for s in seeds)
    seen=set()
    while queue:
        node,path,ch,ah=queue.popleft()
        state=(node,ch,ah)
        if state in seen:continue
        seen.add(state)
        if node in assets and (node not in paths or len(path)<len(paths[node])):paths[node]=path
        for nxt,rel in adj.get(node,[]):
            if nxt in [p['id'] for p in path]:continue
            nc=ch+int(nxt in cs); na=ah+int(nxt in assets)
            if nc>2 or na>2 or (nxt in cs and nc==2 and rel!='related'):continue
            queue.append((nxt,path+[{'id':nxt,'label':(cs|assets)[nxt]['label'],'via':rel}],nc,na))
    privacy=any(s==str(EX.pprl) for s in seeds)
    excluded=[]; results=[]
    # union of graph paths and positive vector candidates; graph-first ordering, no fake scores.
    for aid in set(paths)|{a['id'] for a in base}:
        a=assets[aid]; via='graph' if aid in paths else 'similarity'
        if privacy and a.get('privacy')=='direct':
            excluded.append({**a,'reason':'privacy constraint','via':via})
            continue
        results.append({**a,'via':via,'path':paths.get(aid,[]),'score':score.get(aid,0)})
    results.sort(key=lambda x:(x['via']!='graph',-x['score']))
    elapsed=round((time.perf_counter()-start)*1000,1)
    return {'query':q,'hits':hits,'results':results[:limit*2],'excluded':excluded,'elapsed_ms':elapsed,'method':'hybrid' if seeds else 'similarity'}
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def send(self,obj,code=200):
        b=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        try:
            u=urllib.parse.urlparse(self.path)
            if u.path in ('/','/index.html'):
                b=(ROOT/'index.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers();self.wfile.write(b)
            elif u.path=='/api/search':
                qs=urllib.parse.parse_qs(u.query);q=qs.get('q',[''])[0];limit=int(qs.get('limit',['4'])[0])
                self.send(search(q,limit))
            elif u.path=='/api/ontology':
                c,a,e=snapshot();self.send({'concepts':list(c.values()),'assets':list(a.values()),'edges':e,'readonly':bool(ENDPOINT)})
            elif u.path=='/ontology.ttl':
                if ENDPOINT: return self.send({'error':'RDF export is available in local mode only'},403)
                with LOCK:b=g.serialize(format='turtle').encode()
                self.send_response(200);self.send_header('Content-Type','text/turtle');self.end_headers();self.wfile.write(b)
            else:self.send({'error':'Not found'},404)
        except Exception as e:self.send({'error':str(e)},500)
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length',0));
            if n>100000: return self.send({'error':'Content too large'},413)
            d=json.loads(self.rfile.read(n));cs,_,_=snapshot()
            if self.path=='/api/suggest':return self.send({'hits':match(d.get('text',''),cs)})
            if self.path!='/api/annotate':return self.send({'error':'Not found'},404)
            if ENDPOINT:return self.send({'error':'Remote GraphDB is read-only in this demo'},403)
            title=d.get('title','').strip();body=d.get('body','').strip();tags=d.get('tags',[]);kind=d.get('kind','Guide');privacy=d.get('privacy','general')
            if not title or not body or not tags or any(t not in cs for t in tags) or kind not in ('Guide','Accelerator','Video','Repository','Software') or privacy not in ('general','protected','direct','unknown'):return self.send({'error':'Title, text, valid asset type, privacy classification and at least one approved concept are required'},400)
            import uuid
            a=EX['asset-'+uuid.uuid4().hex]; ann=Graph()
            for p,o in [(RDF.type,EX.KnowledgeAsset),(RDF.type,EX[kind]),(DCTERMS.title,Literal(title)),(EX.body,Literal(body)),(EX.privacyMode,Literal(privacy)),(PROV.wasDerivedFrom,EX['manual-review'])]:ann.add((a,p,o))
            for t in tags:ann.add((a,DCTERMS.subject,URIRef(t)))
            with LOCK:
                previous=Graph();f=ROOT/'annotations.ttl'
                if f.exists():previous.parse(f,format='turtle')
                for t in ann:g.add(t);previous.add(t)
                previous.serialize(f,format='turtle')
            self.send({'id':str(a),'message':'Approved annotation saved to RDF.'})
        except Exception as e:self.send({'error':str(e)},500)
if __name__=='__main__':
    port=int(os.getenv('PORT','8765')); print(f'Connected Knowledge demo: http://127.0.0.1:{port}',flush=True);ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
