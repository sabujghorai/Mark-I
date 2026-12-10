"""
Holo Map: holographic 3D globe plugin for Mark-I / JARVIS.
Put this file in plugins/. Standard library only; needs internet.
"""
from __future__ import annotations

import json
import os
import ssl
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLUGIN = {
    "name": "holo_map",
    "description": (
        "JARVIS 3D globe and place finder. action=locate to open/show/find a geographic "
        "place; action=route for directions; action=mylocation to plot or show the user's CURRENT location ('where am I'); action=photos when the user wants to SEE "
        "images/pictures of a place, school or building; action=nearby to find shops, "
        "service centres, hospitals, ATMs etc. ('find vivo service centres near me'). "
        "Put any village, district or state the user says in 'location'."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {"type": "STRING", "description": "open | locate | mylocation | route | photos | nearby | reset"},
            "location": {"type": "STRING", "description": "Place, route start, photo subject or thing to find nearby"},
            "destination": {"type": "STRING", "description": "Route destination"},
        },
        "required": [],
    },
}

_LOCK, _NET_LOCK = threading.Lock(), threading.Lock()
_CACHE: dict = {}
_LAST_CALL = _LAST_POLL = 0.0
_SERVER = None
_STATE = {"seq": 0, "cmd": None}

_SSL = ssl.create_default_context()
try:
    import certifi
    _SSL.load_verify_locations(certifi.where())
except ImportError:
    if os.path.exists("/etc/ssl/cert.pem"):
        _SSL.load_verify_locations("/etc/ssl/cert.pem")


def _get_json(base: str, params: dict):
    """Cached GET, at most one request per second (Nominatim's limit)."""
    global _LAST_CALL
    url = base + "?" + urllib.parse.urlencode(params)
    with _NET_LOCK:
        if url not in _CACHE:
            if "nominatim" in base:
                time.sleep(max(0.0, 1.05 - (time.monotonic() - _LAST_CALL)))
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mark-I-HoloMap/3.0", "Accept-Language": "en"})
            try:
                with urllib.request.urlopen(req, timeout=12, context=_SSL) as res:
                    data = json.load(res)
            finally:
                _LAST_CALL = time.monotonic()
            if len(_CACHE) > 200:
                _CACHE.clear()
            _CACHE[url] = data
        return _CACHE[url]


def _place(item: dict) -> dict:
    a = item.get("address") or {}
    name = item.get("name") or item.get("display_name", "Unknown").split(",")[0]
    box = item.get("boundingbox")
    return {
        "name": name,
        "full": item.get("display_name", name),
        "lat": float(item["lat"]),
        "lng": float(item["lon"]),
        "type": (item.get("addresstype") or item.get("type") or "place").replace("_", " "),
        "bbox": [float(box[i]) for i in (2, 0, 3, 1)] if box else None,
        "pin": a.get("postcode"),
    }


def _search(query: str) -> list:
    """Nominatim first, then typo-tolerant Photon."""
    found = [_place(i) for i in _get_json("https://nominatim.openstreetmap.org/search",
             {"q": query, "format": "jsonv2", "limit": 6, "addressdetails": 1})]
    if found:
        return found
    data = _get_json("https://photon.komoot.io/api/", {"q": query, "limit": 6, "lang": "en"})
    for f in data.get("features", []):
        p, (lng, lat) = f["properties"], f["geometry"]["coordinates"]
        full = ", ".join(p[k] for k in ("name", "county", "state", "country") if p.get(k))
        found.append(_place({"name": p.get("name"), "display_name": full or query,
                             "lat": lat, "lon": lng, "type": p.get("osm_value")}))
    return found


def _first(query: str) -> dict:
    found = _search(query)
    if not found:
        raise ValueError(f"I couldn't find '{query}'. Add the district or state.")
    return found[0]


def _route(a: dict, b: dict) -> dict:
    data = _get_json("https://router.project-osrm.org/route/v1/driving/"
                     f"{a['lng']},{a['lat']};{b['lng']},{b['lat']}",
                     {"overview": "full", "geometries": "geojson"})
    if not data.get("routes"):
        raise ValueError("No driving route between those places")
    r = data["routes"][0]
    return {"start": a, "end": b, "geometry": r["geometry"],
            "km": round(r["distance"] / 1000, 1), "min": round(r["duration"] / 60)}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JARVIS Holo Map</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.0/dist/maplibre-gl.css">
<script src="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.0/dist/maplibre-gl.js"></script>
<style>
:root{color-scheme:dark;--c:#13e8ff}
*{box-sizing:border-box}
html,body{margin:0;height:100%;overflow:hidden;background:#01060b;color:#c9f8ff;font:12px Menlo,monospace}
#map{position:absolute;inset:0}
.box{position:absolute;left:10px;z-index:2;background:#02141ee6;border:1px solid #13e8ff88;border-radius:10px;box-shadow:0 0 16px #00d9ff33;padding:7px}
#panel{top:10px;width:260px;font-size:10px;max-height:calc(100% - 130px);overflow:auto;display:flex;flex-direction:column;gap:6px}
.row{display:flex;gap:6px;flex-shrink:0}
input,button{font:inherit;background:#041c28;color:#dffcff;border:1px solid #11708a;border-radius:5px;padding:4px 5px;min-width:0}
input{flex:1;width:0}button{cursor:pointer;color:var(--c)}.row.even button{flex:1}
#info:empty{display:none}#info{line-height:1.5}
#results button{display:block;width:100%;text-align:left;margin-top:4px}
.pin{width:22px;height:22px;border-radius:50%;border:3px solid var(--c);background:#fff;box-shadow:0 0 16px var(--c)}
</style></head><body>
<div id="map"></div>
<div class="box" id="panel">
 <div class="row"><input id="q" placeholder="Search place"><button id="go">Locate</button></div>
 <div class="row"><input id="a" placeholder="From"><input id="b" placeholder="To"><button id="rt">Route</button></div>
 <div class="row even"><button id="photos">Photos</button><button id="near">Nearby</button><button id="sat">Satellite</button><button id="me">Me</button><button id="home">Globe</button></div>
 <div id="info"></div><div id="results"></div>
</div>
<script>
const $=id=>document.getElementById(id);
const name=['coalesce',['get','name:en'],['get','name:latin'],['get','name']];
const empty={type:'FeatureCollection',features:[]};
const line=(id,layer,color,width,extra={})=>({id,type:'line',source:'om','source-layer':layer,paint:{'line-color':color,'line-width':width},...extra});
const text=(id,layer,minzoom,size,filter,color='#dcfcff',maxzoom=24)=>({id,type:'symbol',source:'om','source-layer':layer,minzoom,maxzoom,filter,
 layout:{'text-field':name,'text-font':['Noto Sans Regular'],'text-size':size},
 paint:{'text-color':color,'text-halo-color':'#00131c','text-halo-width':1.5}});
const place=(id,classes,min,size,color,max)=>text(id,'place',min,size,['all',['match',['get','class'],classes,true,false],['!=',name,'Eurasia']],color,max);
const roads=text('roadnames','transportation_name',12,11,['has','name']);roads.layout['symbol-placement']='line';

const style={version:8,projection:{type:'globe'},
 glyphs:'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
 sky:{'atmosphere-blend':['interpolate',['linear'],['zoom'],0,.8,5,.5,7,0]},
 sources:{vill:{type:'geojson',data:empty},om:{type:'vector',url:'https://tiles.openfreemap.org/planet'},route:{type:'geojson',data:empty},
  sat:{type:'raster',tileSize:256,maxzoom:18,attribution:'Imagery © Esri',tiles:['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}']}},
 layers:[
  {id:'land',type:'background',paint:{'background-color':'#087f9f'}},
  {id:'water',type:'fill',source:'om','source-layer':'water',paint:{'fill-color':'#021722'}},
  line('coast','water','#7df6ff',.8),
  line('rivers','waterway','#043b50',1,{minzoom:7}),
  {id:'sat',type:'raster',source:'sat',minzoom:11},
  line('country','boundary','#a5fbff',1,{filter:['all',['==',['get','admin_level'],2],['!=',['get','maritime'],1]]}),
  line('state','boundary','#55dcef',.7,{minzoom:3,filter:['match',['get','admin_level'],[3,4,5,6],true,false]}),
  line('roads','transportation','#8cecf8',['interpolate',['linear'],['zoom'],7,.3,15,3],{minzoom:7}),
  {id:'buildings',type:'fill-extrusion',source:'om','source-layer':'building',minzoom:14,paint:{'fill-extrusion-color':'#23b8d0','fill-extrusion-height':['coalesce',['get','render_height'],5],'fill-extrusion-opacity':.7}},
  {id:'route',type:'line',source:'route',paint:{'line-color':'#ffb347','line-width':4}},
  roads,
  text('poi','poi',14,11,['has','name'],'#ffe3a8'),
  place('local',['hamlet','isolated_dwelling','neighbourhood','quarter','suburb'],10,11,'#a9e8f0'),
  place('village',['village'],8,12),
  place('town',['town'],6,13),
  place('city',['city'],4,14,'#fff'),
  place('region',['state','province'],3.5,12,'#8ff3ff',8),
  place('nation',['country'],2,13,'#fff',7),
  place('continent',['continent'],0,15,'#fff',2),
  {id:'vill',type:'symbol',source:'vill',minzoom:10,layout:{'text-field':['get','name'],'text-font':['Noto Sans Regular'],'text-size':12},paint:{'text-color':'#fff','text-halo-color':'#00131c','text-halo-width':1.5}}
 ]};

const fitZoom=lat=>Math.log2(Math.min(innerWidth,innerHeight)*.37*2*Math.PI*Math.cos(lat*Math.PI/180)/512);
const map=new maplibregl.Map({container:'map',style,center:[78,22],zoom:fitZoom(22),maxZoom:19,pixelRatio:Math.min(devicePixelRatio,1.5),fadeDuration:150,maxTileCacheSize:500,attributionControl:{compact:true}});
map.on('error',e=>console.error(e.error));

let pins=[],current=null,touched=false,idle=0,last=0;
const say=t=>$('info').textContent=t;
function clearAll(){pins.forEach(p=>p.remove());pins=[];current=null;$('results').replaceChildren();map.getSource('route')?.setData(empty);}
function pin(p){const el=document.createElement('div');el.className='pin';pins.push(new maplibregl.Marker({element:el}).setLngLat([p.lng,p.lat]).addTo(map));}
function show(p,list=[]){
 touched=true;clearAll();current=p;pin(p);
 say(p.full+(p.pin?' · PIN '+p.pin:''));
 $('results').replaceChildren(...list.filter(x=>x!==p).map(x=>{const b=document.createElement('button');b.textContent=x.full;b.onclick=()=>show(x,list);return b;}));
 const wide=['continent','country','state','state district','county','region'].includes(p.type);
 if(wide&&p.bbox&&p.bbox[2]-p.bbox[0]<180)map.fitBounds([[p.bbox[0],p.bbox[1]],[p.bbox[2],p.bbox[3]]],{padding:80,duration:2000});
 else map.flyTo({center:[p.lng,p.lat],zoom:wide?3:15,pitch:wide?0:45,duration:2000});
}
function showRoute(r){
 touched=true;clearAll();pin(r.start);pin(r.end);
 map.getSource('route').setData({type:'Feature',properties:{},geometry:r.geometry});
 const c=r.geometry.coordinates;
 map.fitBounds(c.reduce((b,x)=>b.extend(x),new maplibregl.LngLatBounds(c[0],c[0])),{padding:100,duration:2500});
 
 say(`${r.start.name} to ${r.end.name}: ${r.km} km, about ${r.min} min`);
}
function home(){touched=false;clearAll();say('');map.flyTo({center:[78,22],zoom:fitZoom(22),pitch:0,bearing:0,duration:2000});idle=performance.now();}

// Smooth idle rotation: frame-rate independent, pauses while you interact.
const calm=matchMedia('(prefers-reduced-motion: reduce)').matches;
['pointerdown','pointerup','wheel','touchend'].forEach(e=>$('map').addEventListener(e,()=>idle=performance.now(),{passive:true}));
function spin(t){
 const dt=Math.min(t-last,50);last=t;
 if(!calm&&t-idle>1500&&!map.isMoving()&&map.getZoom()<4){const c=map.getCenter();map.jumpTo({center:[c.lng+dt*.003,c.lat]});}
 requestAnimationFrame(spin);
}

async function api(path,params){
 const r=await fetch(path+'?'+new URLSearchParams(params)),d=await r.json();
 if(!r.ok)throw new Error(d.error);return d;
}
async function locate(){
 const q=$('q').value.trim();if(!q)return;say('Searching…');
 try{const l=await api('/search',{q});l.length?show(l[0],l):say('Not found. Add the district, or use Nearby.');}catch(e){say(e.message);}
}
$('go').onclick=locate;$('q').onkeydown=e=>{if(e.key==='Enter')locate();};
$('rt').onclick=async()=>{say('Plotting route…');try{showRoute(await api('/route',{a:$('a').value,b:$('b').value}));}catch(e){say(e.message);}};
$('photos').onclick=()=>{const q=$('q').value.trim()||current?.full;q?open('https://www.google.com/search?udm=2&q='+encodeURIComponent(q)):say('Type or select a place first.');};
$('near').onclick=()=>{const q=$('q').value.trim();if(!q)return say('Type what to find, e.g. vivo service center.');
 open('https://www.google.com/maps/search/'+encodeURIComponent(q+(current?' near '+current.lat+','+current.lng:' near me')));};
$('sat').onclick=()=>map.setLayoutProperty('sat','visibility',map.getLayoutProperty('sat','visibility')==='none'?'visible':'none');
$('home').onclick=home;
map.on('click',async e=>{const p=e.lngLat.wrap();say('Looking up…');
 try{const x=await api('/reverse',{lat:p.lat,lng:p.lng});clearAll();touched=true;current=x;pin(x);say(x.full);}catch(err){say(err.message);}});

function placeMe(lat,lng,acc,label){
 const at={lat,lng};clearAll();current=at;pin(at);say(label);
 map.flyTo({center:[lng,lat],zoom:acc<100?17:acc<1000?15:11,duration:2000});
 api('/reverse',at).then(x=>{if(current===at){current={...at,full:x.full};say(label+': '+x.full);}}).catch(()=>{});
}
async function approximate(why){
 try{const j=await(await fetch('https://get.geojs.io/v1/ip/geo.json')).json();
  if(!isFinite(+j.latitude))throw 0;
  placeMe(+j.latitude,+j.longitude,20000,'Rough internet-based guess, not exact ('+why+')');
 }catch(e){say('Location failed: '+why);}
}
let watch=null,stop;
function myLocation(){
 touched=true;say('Finding you…');
 if(!navigator.geolocation)return approximate('no browser support');
 navigator.geolocation.clearWatch(watch);clearTimeout(stop);
 let best=null,done=false;
 const finish=why=>{
  if(done)return;done=true;navigator.geolocation.clearWatch(watch);clearTimeout(stop);
  if(!best)return approximate(why);
  const a=Math.round(best.accuracy);
  placeMe(best.latitude,best.longitude,a,'You are here (±'+a+' m)');
 };
 watch=navigator.geolocation.watchPosition(({coords:c})=>{
  if(!best||c.accuracy<best.accuracy)best=c;
  if(best.accuracy<=50)finish();else say('Improving accuracy… ±'+Math.round(best.accuracy)+' m');
 },e=>{if(e.code===1)finish('permission denied');},{enableHighAccuracy:true,maximumAge:0});
 stop=setTimeout(()=>finish('no response from location services'),12000);
}
$('me').onclick=myLocation;

let timer,box=null;
map.on('moveend',()=>{clearTimeout(timer);timer=setTimeout(async()=>{
 if(map.getZoom()<10)return;
 const b=map.getBounds(),c=map.getCenter();
 if(box&&box.contains(c))return;
 const d=.15,area=[c.lat-d,c.lng-d,c.lat+d,c.lng+d].join();
 try{const res=await fetch('https://overpass-api.de/api/interpreter?data='+encodeURIComponent(`[out:json][timeout:15];node[place~"^(village|hamlet|isolated_dwelling|locality)$"][name](${area});out 1500;`));
  const j=await res.json();
  map.getSource('vill').setData({type:'FeatureCollection',features:j.elements.map(n=>({type:'Feature',properties:{name:n.tags['name:en']||n.tags.name},geometry:{type:'Point',coordinates:[n.lon,n.lat]}}))});
  box=new maplibregl.LngLatBounds([c.lng-d/2,c.lat-d/2],[c.lng+d/2,c.lat+d/2]);
 }catch(e){console.error(e);}
},700);});

let seq=0;
async function poll(){
 try{const s=await api('/state',{});
  if(s.seq!==seq){seq=s.seq;const c=s.cmd;
   c.kind==='me'?myLocation():c.kind==='place'?show(c.results[0],c.results):c.kind==='route'?showRoute(c.route):home();}
 }catch(e){}
 setTimeout(poll,400);
}
map.on('load',()=>{requestAnimationFrame(spin);poll();});
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body: bytes, kind: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global _LAST_POLL
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        status = 200
        try:
            if url.path == "/":
                return self._send(PAGE.encode(), "text/html")
            if url.path == "/state":
                _LAST_POLL = time.monotonic()
                with _LOCK:
                    data = dict(_STATE)
            elif url.path == "/search":
                data = _search(q["q"])
            elif url.path == "/reverse":
                data = _get_json("https://nominatim.openstreetmap.org/reverse", {
                    "lat": q["lat"], "lon": q["lng"], "format": "jsonv2", "addressdetails": 1})
                if "lat" not in data:
                    raise ValueError("No named place at this point")
                data = _place(data)
            elif url.path == "/route":
                data = _route(_first(q["a"]), _first(q["b"]))
            else:
                data, status = {}, 404
        except Exception as exc:
            data, status = {"error": str(exc)}, 500
        self._send(json.dumps(data).encode(), "application/json", status)


def _publish(cmd: dict) -> None:
    global _SERVER
    with _LOCK:
        if _SERVER is None:
            try:
                _SERVER = ThreadingHTTPServer(("127.0.0.1", 8765), _Handler)
            except OSError:
                _SERVER = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            threading.Thread(target=_SERVER.serve_forever, daemon=True).start()
        _STATE.update(seq=time.time_ns() // 1_000_000, cmd=cmd)
        url = f"http://127.0.0.1:{_SERVER.server_address[1]}/"
    if time.monotonic() - _LAST_POLL > 3 and not webbrowser.open(url, new=2):
        raise RuntimeError(f"Open this address in your browser: {url}")


def run(parameters: dict, player=None, session_memory=None) -> str:
    action, location, destination = (
        str(parameters.get(k) or "").strip() for k in ("action", "location", "destination"))
    action = action.lower() or ("route" if destination else "locate" if location else "open")
    words = location.lower().replace("the ", "").strip(" .?!")
    if action in {"locate", "open", "search", "zoom", "plot", "show"} and words in {
            "me", "my location", "current location", "my current location",
            "here", "my position", "where i am"}:
        action = "mylocation"
    try:
        if action in {"photos", "images", "nearby"}:
            if not location:
                return "Which place or service do you mean?"
            if action == "nearby":
                if not any(w in f" {location.lower()} " for w in (" near ", " in ")):
                    location += " near me"
                url = "https://www.google.com/maps/search/" + urllib.parse.quote(location, safe="")
                reply = f"Showing {location} on Google Maps."
            else:
                url = "https://www.google.com/search?udm=2&q=" + urllib.parse.quote_plus(location)
                reply = f"Showing images of {location}."
            if not webbrowser.open(url, new=2):
                return f"Open this address: {url}"
        elif action in {"route", "directions"}:
            if not location or not destination:
                return "Please give both the starting point and the destination."
            route = _route(_first(location), _first(destination))
            _publish({"kind": "route", "route": route})
            reply = f"Route plotted: {route['km']} kilometres, about {route['min']} minutes."
        elif action == "mylocation":
            _publish({"kind": "me"})
            reply = "Plotting your current location. Allow location access if the browser asks."
        elif location and action != "reset":
            results = _search(location)
            if not results:
                return f"I couldn't find {location}. Which district is it in?"
            _publish({"kind": "place", "results": results})
            reply = f"Located {results[0]['full']}."
        else:
            _publish({"kind": "home"})
            reply = "Holo Map is online."
        if player:
            try:
                player.write_log(f"SYS: {reply}")
            except Exception:
                pass
        return reply
    except Exception as exc:
        return f"Holo Map failed: {exc}"