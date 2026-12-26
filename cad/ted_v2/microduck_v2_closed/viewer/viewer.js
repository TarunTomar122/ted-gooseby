import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
const $=s=>document.querySelector(s), canvas=$('canvas'), renderer=new T.WebGLRenderer({canvas,antialias:true});
renderer.setPixelRatio(Math.min(2,devicePixelRatio));
const scene=new T.Scene(), camera=new T.OrthographicCamera(-1,1,1,-1,1,4000);
scene.background=new T.Color('#f1f2f1');
scene.environment=new T.PMREMGenerator(renderer).fromScene(new RoomEnvironment(),.04).texture;
const lamp=new T.DirectionalLight(0xffffff,0.82);
lamp.position.set(350,600,380);scene.add(lamp);
const controls=new OrbitControls(camera,canvas);
const [models,raw]=tedData;
const unpack=(s,t)=>new t(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer);
const geo=raw.map(([v,f])=>{
 const g=new T.BufferGeometry();
 g.setAttribute('position',new T.BufferAttribute(unpack(v,Float32Array),3));
 g.setIndex(new T.BufferAttribute(unpack(f,Uint32Array),1));
 return g;
});
const HEAD_EX={torso_shell:[0,0,70],face_panel:[45,0,0],face:[45,0,0],head_oled_glass:[30,0,0],head_oled_glow:[30,0,0],eye_l:[30,0,0],eye_r:[30,0,0],
 head_oled_pcb:[20,0,0],head_cam_body:[25,-15,25],head_cam_lens:[25,-15,25],head_xiao:[0,-25,15],head_xiao_parts:[0,-25,15],
 tether_fin:[0,0,100],deck:[0,0,30],torso_base:[0,0,0]};
const shells=[];
const robots=models.map((items,i)=>{
 const frame=new T.Group();scene.add(frame);
 const body=new T.Group();frame.add(body);body.rotation.x=-Math.PI/2;
 for(const [key,id,mid,color,newPart] of items){
  const motor=key.endsWith('_servo');
  const shell=key==='torso_shell';
  const m=new T.Mesh(geo[id],new T.MeshStandardMaterial({color,flatShading:true,side:T.DoubleSide,roughness:.78,envMapIntensity:.72,transparent:shell}));
  if(shell)shells.push(m.material);
  const side=key.startsWith('l_')?1:key.startsWith('r_')?-1:0;
  const h=key.includes('ankle')?-65:key.includes('sole')?-88:key.includes('knee')?-33:key.includes('pitch')?-12:key.includes('roll')?10:side?38:0;
  // head and torso parts: their own offsets (sim frame, x forward, z up), as in cad/head_v10/viewer_v12.py; the base stays put
  const d=side?[0,side*(newPart?83:motor?14:43),h]:(HEAD_EX[key]||[0,0,0]);
  m.userData={base:new T.Vector3(...mid),delta:new T.Vector3(...d),motor};
  body.add(m);
 }
 return {frame,body};
});
const info=[['Ted V1','156 mm','Original legs: hips 56 mm apart, pitch motors 50 mm outboard, 100 x 56 mm feet.'],['Ted V2 open','102 mm','Teal parts are the open MicroDuck V2 legs: hips 42 mm apart, ankle motor in the shin, 66 x 50 mm feet.'],['Ted V2 closed','102 mm','Same joints as V2 open. White: closed hip pod and drumstick thigh. Orange: wedge shoe. Grey: open shin.']];
const N=models.length;
const nav=[...document.querySelectorAll('nav button')];
let mode=innerWidth<600?2:0;
function refresh(){
 const amount=+$('#ex').value/100;
 robots.forEach(({frame,body},i)=>{
  frame.visible=!mode||mode===i+1;frame.position.x=mode?0:(i-(N-1)/2)*(330+amount*120);
  body.children.forEach(m=>{const u=m.userData;m.visible=!u.motor||$('#motors').checked;m.position.copy(u.base).addScaledVector(u.delta,amount);});
 });
 const w=canvas.clientWidth,h=canvas.clientHeight,aspect=w/h;
 const span=Math.max((486+amount*202)*aspect,mode?330+amount*200:(720+amount*300)*N/2);
 Object.assign(camera,{left:-span/2,right:span/2,top:span/aspect/2,bottom:-span/aspect/2});
 camera.updateProjectionMatrix();renderer.setSize(w,h,false);renderer.render(scene,camera);
}
function reset(front=false){
 camera.position.set(0,171+(front?0:132),950);camera.zoom=1;
 controls.target.set(0,171,0);robots.forEach(r=>r.frame.rotation.y=-Math.PI/2+(front?0:.32));
 controls.update();refresh();
}
function choose(i){
 mode=i;nav.forEach((b,k)=>b.setAttribute('aria-pressed',i===k));
 $('#labels').innerHTML=info.map(([title,width],j)=>i&&i!==j+1?'':'<div>'+title+'<small>'+width+' stance</small></div>').join('');
 $('#note').textContent=mode?info[mode-1][2]:'Same scale, legs straight. Teal: open V2 parts. White and orange: closed V2 parts.';
 reset();
}
$('#xr').onchange=e=>{for(const s of shells){s.opacity=e.target.checked?.22:1;s.depthWrite=!e.target.checked}refresh()};
nav.forEach((b,i)=>b.onclick=()=>choose(i));$('#ex').oninput=refresh;$('#motors').onchange=refresh;
$('#front').onclick=()=>reset(true);$('#reset').onclick=()=>{$('#ex').value=0;$('#motors').checked=true;$('#xr').checked=false;$('#xr').onchange({target:$('#xr')});reset();};
controls.addEventListener('change',()=>renderer.render(scene,camera));new ResizeObserver(refresh).observe($('#stage'));choose(mode);
