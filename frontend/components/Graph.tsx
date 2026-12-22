'use client';
import {useEffect,useRef,useState} from 'react';
import cytoscape from 'cytoscape';
import type {Molecule} from './types';
import {saveBlob} from './types';

export default function Graph({molecule}:{molecule:Molecule}) {
 const host=useRef<HTMLDivElement>(null), instance=useRef<cytoscape.Core|null>(null);
 const [inspection,setInspection]=useState<Record<string,any>|null>(null);
 useEffect(()=>{if(!host.current)return;setInspection(null);const cy=cytoscape({container:host.current,elements:[...molecule.graph.nodes,...molecule.graph.edges],layout:{name:'preset',fit:true,padding:45},style:[
  {selector:'node',style:{label:'data(element)','background-color':'#334155',color:'#fff','text-valign':'center','text-halign':'center','font-size':14,width:32,height:32,'border-width':2,'border-color':'#fff'}},
  {selector:'node[element="N"]',style:{'background-color':'#2563eb'}},{selector:'node[element="O"]',style:{'background-color':'#dc2626'}},{selector:'node[element="F"]',style:{'background-color':'#15803d'}},
  {selector:'edge',style:{width:2,'line-color':'#64748b','curve-style':'bezier',label:'data(bond_type)','font-size':10,'text-background-color':'#fff','text-background-opacity':1,'text-background-padding':'2px'}},
  {selector:'edge[bond_type="DOUBLE"]',style:{width:5,'line-style':'double'}},{selector:'edge[bond_type="TRIPLE"]',style:{width:7,'line-style':'double'}},{selector:'edge[bond_type="AROMATIC"]',style:{'line-style':'dashed',width:3}},
  {selector:':selected',style:{'overlay-color':'#0f766e','overlay-opacity':.2,'overlay-padding':6}}
 ]});instance.current=cy;cy.on('tap','node, edge',event=>setInspection(event.target.data()));
 const observer=new ResizeObserver(()=>{cy.resize();cy.fit(undefined,45);});observer.observe(host.current);
 return ()=>{observer.disconnect();cy.destroy();instance.current=null;};},[molecule]);
 return <div><div className="graph-toolbar"><button onClick={()=>instance.current?.fit(undefined,45)}>Reset view</button><button aria-label="Zoom in" onClick={()=>instance.current?.zoom((instance.current?.zoom()||1)*1.2)}>Zoom +</button><button aria-label="Zoom out" onClick={()=>instance.current?.zoom((instance.current?.zoom()||1)/1.2)}>Zoom −</button><button onClick={()=>{const cy=instance.current;if(cy)saveBlob(cy.png({output:'blob',bg:'#ffffff',scale:2}) as unknown as Blob,'molecular-graph.png');}}>Save PNG</button></div>
 <div ref={host} className="graph-canvas" role="img" aria-label={`Interactive molecular graph: ${molecule.smiles}, ${molecule.components} components`}/>
 <p className="caption">Drag to pan; scroll or use controls to zoom. {molecule.components} connected component{molecule.components!==1?'s':''}. Atom indices refer to the converted molecule.</p>
 <div className="legend"><span>● C · charcoal</span><span className="nitrogen">● N · blue</span><span className="oxygen">● O · red</span><span className="fluorine">● F · green</span></div>
 <p className="caption">Single: thin · Double: parallel · Triple: thick parallel, labeled TRIPLE · Aromatic: dashed. Bond labels give the exact type.</p>
 <label>Inspect an atom or bond<select value={inspection?.id||''} onChange={e=>{const el=instance.current?.getElementById(e.target.value);if(el?.length){instance.current?.elements().unselect();el.select();setInspection(el.data());}else setInspection(null);}}><option value="">Select an element</option>{molecule.graph.nodes.map(n=><option key={n.data.id} value={n.data.id}>Atom {n.data.index}: {n.data.element} · component {n.data.component+1}</option>)}{molecule.graph.edges.map(e=><option key={e.data.id} value={e.data.id}>Bond {e.data.source}–{e.data.target}: {e.data.bond_type}</option>)}</select></label>
 {inspection&&<dl className="inspection">{Object.entries(inspection).map(([k,v])=><div key={k}><dt>{k.replaceAll('_',' ')}</dt><dd>{String(v)}</dd></div>)}</dl>}</div>;
}

function Matrix({values,columns,title}:{values:number[][];columns:string[];title:string}) {
 const cell=39,left=35,top=72;
 return <div className="matrix-scroll"><svg role="img" aria-label={title} viewBox={`0 0 ${left+columns.length*cell+10} ${top+values.length*cell+25}`} style={{minWidth:columns.length*cell+left,width:'100%',maxHeight:510}}>
 {columns.map((label,i)=><text key={i} x={left+i*cell+20} y={top-8} transform={`rotate(-40 ${left+i*cell+20} ${top-8})`} fontSize="11" fill="#334155">{label}</text>)}
 {values.map((row,i)=><g key={i}><text x="8" y={top+i*cell+24} fontSize="12" fill="#334155">{i}</text>{row.map((v,j)=><g key={j}><rect x={left+j*cell} y={top+i*cell} width={cell-2} height={cell-2} rx="3" fill={`rgba(15,118,110,${.08+.92*Math.max(0,Math.min(1,v))})`}/><text x={left+j*cell+cell/2} y={top+i*cell+23} textAnchor="middle" fontSize="10" fill={v>.55?'#fff':'#134e4a'}>{v.toFixed(2)}</text><title>{`row ${i}, ${columns[j]}: ${v}`}</title></g>)}</g>)}
 </svg></div>;
}
export function Tensors({molecule}:{molecule:Molecule}) {
 const [channel,setChannel]=useState(0),[discrete,setDiscrete]=useState(false);
 const r=molecule.raw;
 return <div className="technical"><p>Raw generator probabilities and post-argmax tensors retain all nine slots. These are not the final molecular graph. Conversion removes padding and isolated atoms.</p>
 <label className="check"><input type="checkbox" checked={discrete} onChange={e=>setDiscrete(e.target.checked)}/> Show discretized tensors (after argmax and adjacency diagonal removal)</label>
 <h4>Atom-feature matrix · 9 × 5</h4><Matrix values={discrete?r.discrete_features:r.features} columns={r.atom_labels} title="Atom feature matrix"/>
 <h4>Adjacency matrix · 9 × 9 per channel</h4><label>Bond channel<select value={channel} onChange={e=>setChannel(Number(e.target.value))}>{r.bond_labels.map((b,i)=><option value={i} key={b}>{b}</option>)}</select></label><Matrix values={(discrete?r.discrete_adjacency:r.adjacency)[channel]} columns={Array.from({length:9},(_,i)=>String(i))} title={`Adjacency ${r.bond_labels[channel]}`}/>
 <p className="caption">Rows and columns use raw slot indices (0–8). Padding is the no-atom class; no-bond is the fifth adjacency channel. Probability color scale: pale = 0, teal = 1. Hover for exact values.</p>
 <h4>Final atom → raw slot</h4><div className="mapping">{r.final_to_raw.map((raw,final)=><span key={final}>{final} → {raw}</span>)}</div><p className="caption">Raw slots removed: {Array.from({length:9},(_,i)=>i).filter(i=>!r.final_to_raw.includes(i)).join(', ')||'none'}</p></div>;
}
