import type { Metadata } from 'next';
import './globals.css';
export const metadata: Metadata = {title:'Molecular Studio | Small Molecular Graph Generation',description:'A traceable research workspace for molecular graph generation, structures, and scientific analytics.'};
export default function Layout({children}:{children:React.ReactNode}) { return <html lang="en"><body>{children}</body></html>; }
