export type Resource={loaded:boolean;file:string;message:string;sha256?:string};
export type ModelStatus={ready:boolean;device:string;resources:Record<string,Resource>;latent_dim:number;max_atoms:number;checkpoint_sha256:string|null};
export type Molecule={id:number;smiles:string;metrics:Record<string,number|null>;connected:boolean;components:number;duplicate:boolean;novel:boolean|null;atom_count:number;accepted:boolean;graph:{nodes:{data:Record<string,any>;position:{x:number;y:number}}[];edges:{data:Record<string,any>}[]};raw:{features:number[][];adjacency:number[][][];discrete_features:number[][];discrete_adjacency:number[][][];final_to_raw:number[];atom_labels:string[];bond_labels:string[]}};
export type Job={id:string;state:string;settings:{count:number;max_attempts:number;selection:string};seed:number;attempted:number;accepted:number;results:Molecule[];message:string;elapsed_seconds:number;checkpoint_sha256:string|null;progress:{attempted:number;accepted:number;seconds:number}[]};
export type Bin={bin:string;count:number};
export type Analytics={population:string;counts:Record<string,number>;rates:Record<string,number|null>;properties:Record<string,{histogram:Bin[];available:number;missing:number}>;atom_counts:Bin[];bond_types:Bin[];scatter:{qed:number;logp:number;id:number}[];definitions:Record<string,string>};
export type History={available:boolean;source:string;message:string;series:{metric:string;axis:string;points:{x:number;value:number}[]}[]};
export const API=process.env.NEXT_PUBLIC_API_URL || '/api';
export async function request<T>(path:string,options?:RequestInit):Promise<T>{const res=await fetch(API+path,options);if(!res.ok){let message=`Request failed (${res.status})`;try{const body=await res.json();message=typeof body.detail==='string'?body.detail:JSON.stringify(body.detail);}catch{}throw Error(message);}return res.json();}
export function format(v:number|null|undefined,digits=3){return v==null?'Unavailable':v.toFixed(digits);}
export async function download(path:string,name:string){const res=await fetch(API+path);if(!res.ok)throw Error(`Download failed (${res.status})`);saveBlob(await res.blob(),name);}
export function saveBlob(blob:Blob,name:string){const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
