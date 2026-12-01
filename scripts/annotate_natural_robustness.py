"""Mouse-driven local annotation UI; input manifest is never modified."""
import argparse, json, os, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAGE = r'''<!doctype html><meta charset="utf-8"><title>PetVision annotations</title>
<style>body{font:14px system-ui;margin:18px;background:#f5f6f8}header{position:sticky;top:0;background:#f5f6f8;padding-bottom:10px}#bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}button,select,input{font:inherit;padding:5px}button{cursor:pointer}#canvas{border:1px solid #888;background:#222;max-width:100%;cursor:crosshair}.box{background:#fff;padding:6px;margin:5px 0;border:1px solid #ccd0d6;display:flex;gap:6px;align-items:center;flex-wrap:wrap}.muted{color:#667085}.done{color:#087f35}.warn{color:#a34b00}</style>
<header><h2>Fresh natural-robustness annotations</h2><div id="bar"><button onclick="prev()">Prev</button><button onclick="next()">Next</button><button onclick="jump('uncertain')">Next uncertain</button><button onclick="jump('unreviewed')">Next unreviewed</button><select id="pick" onchange="selectRow(+this.value)"></select><button onclick="save(false)">Save</button><button onclick="save(true)">Save + approve</button><span id="progress"></span><span id="status" class="muted"></span></div><p>Drag on the image to draw. Select/delete boxes below. Shortcuts: Left/Right = previous/next, Ctrl+S = save, Delete = remove selected box.</p><div id="flags" class="warn"></div><label>Conditions <input id="conditions" size="55" placeholder="low_contrast, crowded"></label> <label>Severity <select id="severity"><option value="">unspecified</option><option value="none">none</option><option>mild</option><option>moderate</option><option>severe</option></select></label></header><canvas id="canvas"></canvas><div id="boxes"></div>
<script>
let doc=__DOC__, rows=doc.rows||doc, i=0, selected=-1, drawing=null;
const cv=document.querySelector('#canvas'), ctx=cv.getContext('2d'), img=new Image();
const pick=document.querySelector('#pick'), progress=document.querySelector('#progress'), status=document.querySelector('#status');
const boxes=document.querySelector('#boxes'), conditions=document.querySelector('#conditions'), severity=document.querySelector('#severity'), flags=document.querySelector('#flags');
function cur(){return rows[i]}
function init(){pick.innerHTML=rows.map((r,n)=>`<option value="${n}">${n+1}/${rows.length} ${r.image_id}</option>`).join(''); selectRow(0)}
function selectRow(n){i=Math.max(0,Math.min(rows.length-1,n));pick.value=i;selected=-1;conditions.value=(cur().conditions||[]).join(', ');severity.value=cur().severity||'';flags.textContent=(cur().review_flags||[]).join(' | ');img.onload=()=>{cv.width=img.naturalWidth;cv.height=img.naturalHeight;render()};img.src='/image?i='+i}
function msg(s,c='muted'){status.textContent=s;status.className=c}
function render(){ctx.drawImage(img,0,0);(cur().truths||[]).forEach((b,n)=>{let z=b.bbox;ctx.strokeStyle=n===selected?'#00e676':'#ff3b30';ctx.lineWidth=Math.max(2,cv.width/400);ctx.strokeRect(z[0],z[1],z[2]-z[0],z[3]-z[1]);ctx.fillStyle=ctx.strokeStyle;ctx.fillText(`${n+1} ${b.class_id===15?'cat':'dog'}`,z[0]+3,z[1]+14)});progress.textContent=`${i+1}/${rows.length} | ${rows.filter(r=>r.reviewed).length} reviewed | ${rows.filter(r=>r.uncertain).length} uncertain | ${rows.filter(r=>r.annotations_frozen).length} frozen`;boxes.innerHTML=(cur().truths||[]).map((b,n)=>`<div class="box"><b>Box ${n+1}</b><select onchange="species(${n},this.value)"><option ${b.class_id===15?'selected':''} value="cat">cat</option><option ${b.class_id===16?'selected':''} value="dog">dog</option></select>${b.bbox.map((v,k)=>`<input type="number" step="1" value="${Math.round(v)}" onchange="coord(${n},${k},this.value)" aria-label="box ${n+1} coordinate ${k+1}" style="width:65px">`).join('')}<button onclick="selected=${n};render()">Select</button><button onclick="cur().truths.splice(${n},1);selected=-1;render()">Delete</button></div>`).join('')||'<span class="muted">No boxes - draw one above.</span>'}
function species(n,s){cur().truths[n].class_id=s==='cat'?15:16;render()}
function coord(n,k,v){let x=Number(v);if(Number.isFinite(x))cur().truths[n].bbox[k]=Math.max(0,x);render()}
function pt(e){let r=cv.getBoundingClientRect();return[Math.max(0,Math.min(cv.width,(e.clientX-r.left)*cv.width/r.width)),Math.max(0,Math.min(cv.height,(e.clientY-r.top)*cv.height/r.height))]}
cv.onmousedown=e=>drawing=pt(e);cv.onmouseup=e=>{if(!drawing)return;let q=pt(e),b=[Math.min(drawing[0],q[0]),Math.min(drawing[1],q[1]),Math.max(drawing[0],q[0]),Math.max(drawing[1],q[1])];drawing=null;if(b[2]-b[0]>=3&&b[3]-b[1]>=3){cur().truths.push({class_id:15,bbox:b});selected=cur().truths.length-1;render()}}
function prev(){selectRow(i-1)} function next(){selectRow(i+1)}
function jump(kind){for(let n=1;n<=rows.length;n++){let j=(i+n)%rows.length;if((kind==='uncertain'&&rows[j].uncertain)||(kind==='unreviewed'&&!rows[j].reviewed)){selectRow(j);return}}msg(`No ${kind} images remaining`)}
document.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();save(false)}else if(e.key==='ArrowLeft'){e.preventDefault();prev()}else if(e.key==='ArrowRight'){e.preventDefault();next()}else if(e.key==='Delete'&&selected>=0){e.preventDefault();cur().truths.splice(selected,1);selected=-1;render()}})
function save(approve){cur().conditions=conditions.value.split(',').map(x=>x.trim()).filter(Boolean);cur().severity=severity.value;cur().reviewed=true;let payload={...doc,rows,status:approve?'approved_fresh':'candidate_manifest_annotated',annotation_source:'manual_mouse_ui'};if(approve)rows.forEach(r=>{r.annotations_frozen=true;r.reviewed=true});fetch('/save',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(payload)}).then(r=>r.json()).then(x=>msg(x.message,x.ok?'done':'warn')).catch(e=>msg(e,'warn'))}
init();
</script>'''

def load(path):
    data=json.loads(Path(path).read_text(encoding='utf-8')); rows=data.get('rows',data) if isinstance(data,(dict,list)) else []
    if not isinstance(rows,list) or not rows: raise ValueError('manifest must contain a non-empty rows list')
    for r in rows: r.setdefault('truths',[]); r.setdefault('conditions',[]); r.setdefault('severity','')
    return data,rows

class Handler(BaseHTTPRequestHandler):
    def active_path(self):
        out=Path(self.server.output_path)
        return out if out.exists() else Path(self.server.input_path)
    def out(self,code,body,typ='text/html; charset=utf-8'):
        body=body.encode() if isinstance(body,str) else body; self.send_response(code); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u=urlparse(self.path)
        if u.path=='/': _,rows=load(self.active_path()); self.out(200,PAGE.replace('__DOC__',json.dumps({'rows':rows})))
        elif u.path=='/image':
            try:
                n=int(parse_qs(u.query).get('i',['-1'])[0]); _,rows=load(self.active_path()); p=Path(rows[n]['path']).resolve(); typ={'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png','.webp':'image/webp'}.get(p.suffix.lower(),'application/octet-stream'); self.out(200,p.read_bytes(),typ)
            except Exception as e:self.out(404,str(e),'text/plain')
        else:self.out(404,'not found','text/plain')
    def do_POST(self):
        if urlparse(self.path).path!='/save':self.out(404,'not found');return
        try:
            n=int(self.headers.get('Content-Length','0')); payload=json.loads(self.rfile.read(n)); _,orig=load(self.server.input_path); rows=payload.get('rows',[])
            if len(rows)!=len(orig) or [r.get('image_id') for r in rows]!=[r.get('image_id') for r in orig]:raise ValueError('row count or image IDs do not match candidate manifest')
            for r in rows:
                for b in r.get('truths',[]):
                    if b.get('class_id') not in (15,16) or len(b.get('bbox',[]))!=4:raise ValueError('invalid box')
            out=Path(self.server.output_path);out.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix=out.name+'.',dir=out.parent);os.close(fd);Path(tmp).write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8');os.replace(tmp,out);self.out(200,json.dumps({'ok':True,'message':f'Saved {out}'}),'application/json')
        except Exception as e:self.out(400,json.dumps({'ok':False,'message':str(e)}),'application/json')
    def log_message(self,*args):pass

def main():
    ap=argparse.ArgumentParser();ap.add_argument('manifest',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--port',type=int,default=8765);a=ap.parse_args();load(a.manifest);out=a.output or a.manifest.with_name(a.manifest.stem+'.annotated.json');s=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);s.input_path=a.manifest;s.output_path=out;print(f'http://127.0.0.1:{a.port} (saving to {out})',flush=True);s.serve_forever()
if __name__=='__main__':main()
