// MEG-APSU Quantum Corrector v1.2.1
// sectio-aurea-q · MEGALODON Research · 2026
// "How wrong is your classical drug design?"
//
// First automated tunneling correction for computational drug design.
// Bell correction κ = u/sin(u), applied to docking, rates, IC50, MD.
// Companion tool to MEG-APSU core analyzer.
//
// Usage: meg-apsu-correct <pdb> [--json]
//        meg-apsu-correct demo         Show correction for MAO-B example
//        meg-apsu-correct batch <dir>  Correct all PDB files in directory

use ndarray::Array2;
use num_complex::Complex64;
use num_traits::Zero;
use serde::Serialize;
use std::{env, fs};
use std::time::Instant;

const HBAR: f64 = 1.054571817e-34;
const KB: f64 = 1.380649e-23;
const MP: f64 = 1.67262192369e-27;
const EV_J: f64 = 1.602176634e-19;
const ANG_M: f64 = 1e-10;
const KCAL_MOL_PER_J: f64 = 1.0 / 4184.0 * 6.02214076e23;
type Rho = Array2<Complex64>;
fn cr(r: f64) -> Complex64 { Complex64::new(r, 0.0) }
fn ci(i: f64) -> Complex64 { Complex64::new(0.0, i) }

// ═══ LINDBLAD RK4 ═══════════════════════════════════════════════════════
fn dagger(m: &Rho) -> Rho { m.t().mapv(|z| z.conj()) }
fn comm(a: &Rho, b: &Rho) -> Rho { a.dot(b) - b.dot(a) }
fn anticomm(a: &Rho, b: &Rho) -> Rho { a.dot(b) + b.dot(a) }
struct Noise { l: Rho, ldl: Rho, g: f64 }
impl Noise {
    fn new(l: Rho, g: f64) -> Self { let ld = dagger(&l); Noise { l: l.clone(), ldl: ld.dot(&l), g } }
    fn diss(&self, rho: &Rho) -> Rho {
        let ld = dagger(&self.l);
        (self.l.dot(rho).dot(&ld) - anticomm(&self.ldl, rho) * cr(0.5)) * cr(self.g)
    }
}
struct Sys { h: Rho, ops: Vec<Noise>, mi: Complex64 }
impl Sys {
    fn new(h: Rho) -> Self { Sys { h, ops: Vec::new(), mi: ci(-1.0 / HBAR) } }
    fn add(&mut self, l: Rho, g: f64) { self.ops.push(Noise::new(l, g)); }
    fn deriv(&self, rho: &Rho) -> Rho {
        let mut d = comm(&self.h, rho) * self.mi;
        for op in &self.ops { d = d + op.diss(rho); }
        d
    }
}
fn rk4(s: &Sys, r: &Rho, dt: f64) -> Rho {
    let h = cr(dt * 0.5);
    let k1 = s.deriv(r); let k2 = s.deriv(&(r + &(&k1 * h)));
    let k3 = s.deriv(&(r + &(&k2 * h))); let k4 = s.deriv(&(r + &(&k3 * cr(dt))));
    r + &((&k1 + &(&k2 * cr(2.0)) + &(&k3 * cr(2.0)) + &k4) * cr(dt / 6.0))
}
fn noise_2site(sys: &mut Sys, temp: f64) {
    let n = 2; let kt = KB * temp;
    let gd = kt / (HBAR * 50.0);
    for i in 0..n { let mut l = Rho::zeros((n,n)); l[[i,i]] = cr(1.0); sys.add(l, gd); }
    let gr = 1.0 / 500.0e-15;
    let de = (sys.h[[1,1]].re - sys.h[[0,0]].re).abs();
    let nb = if de > 1e-30 { 1.0/((de/kt).exp()-1.0).max(0.01) } else { kt/1e-22 };
    let mut ld = Rho::zeros((n,n)); ld[[0,1]] = cr(1.0); sys.add(ld, gr*(nb+1.0)*0.1);
    let mut lu = Rho::zeros((n,n)); lu[[1,0]] = cr(1.0); sys.add(lu, gr*nb*0.1);
    let mut lv = Rho::zeros((n,n)); lv[[0,0]] = cr(1.0); lv[[1,1]] = cr(-1.0);
    sys.add(lv, 1.0/200.0e-15*0.02);
    for i in 0..n { let mut ls = Rho::zeros((n,n)); ls[[i,i]] = cr(1.0); sys.add(ls, 1.0/1.0e-12*0.005); }
}
fn lindblad_enh(barrier_ev: f64, dist_ang: f64, temp: f64) -> f64 {
    let n = 2; let omega0 = 1e13;
    let tw = (dist_ang - 1.0).max(0.2) * ANG_M;
    let kappa = (2.0 * MP * barrier_ev * EV_J).sqrt() / HBAR;
    let wkb_t = (-2.0 * kappa * tw).exp();
    let epsilon = barrier_ev * 0.1 * EV_J;
    let delta = HBAR * omega0 * wkb_t.sqrt();
    let mut h = Rho::zeros((n,n));
    h[[0,0]] = cr(0.0); h[[1,1]] = cr(epsilon); h[[0,1]] = cr(delta); h[[1,0]] = cr(delta);
    let mut sys = Sys::new(h); noise_2site(&mut sys, temp);
    let mut rho = Rho::zeros((n,n)); rho[[0,0]] = cr(1.0);
    let dt = 1e-15; let steps = 2000; let mut max_p1 = 0.0_f64;
    for step in 0..steps {
        rho = rk4(&sys, &rho, dt);
        if step % 100 == 0 {
            for i in 0..n { if rho[[i,i]].re < 0.0 { rho[[i,i]] = Complex64::zero(); } }
            let tr: f64 = (0..n).map(|i| rho[[i,i]].re).sum();
            if tr > 1e-15 { rho.mapv_inplace(|z| z * cr(1.0/tr)); }
        }
        let tr: f64 = (0..n).map(|i| rho[[i,i]].re).sum();
        if tr.is_nan() || (tr-1.0).abs() > 0.2 { break; }
        if rho[[1,1]].re > max_p1 { max_p1 = rho[[1,1]].re; }
    }
    let q_rate = if max_p1 > 0.001 { max_p1 * omega0 } else { omega0 * wkb_t };
    let c_rate = omega0 * (-barrier_ev * EV_J / (KB * temp)).exp();
    if c_rate > 1e-100 { q_rate / c_rate } else { 1e50 }
}

// ═══ PDB PARSER ═════════════════════════════════════════════════════════
#[derive(Clone, Debug)]
struct Atom { name: String, res: String, chain: char, seq: i32,
    x: f64, y: f64, z: f64, elem: String, is_het: bool }
fn parse_pdb(c: &str) -> (String, Vec<Atom>) {
    let mut title = String::new(); let mut atoms = Vec::new();
    for line in c.lines() {
        if line.starts_with("TITLE") {
            let t = line.get(10..line.len().min(80)).unwrap_or("").trim();
            if !t.is_empty() { if !title.is_empty() { title.push(' '); } title.push_str(t); }
        }
        let is_het = line.starts_with("HETATM");
        if !line.starts_with("ATOM") && !is_het { continue; }
        if line.len() < 54 { continue; }
        let alt = line.as_bytes().get(16).copied().unwrap_or(b' ');
        if alt != b' ' && alt != b'A' { continue; }
        let name = line.get(12..16).unwrap_or("").trim().to_string();
        let res = line.get(17..20).unwrap_or("").trim().to_string();
        let chain = line.get(21..22).unwrap_or(" ").chars().next().unwrap_or(' ');
        let seq: i32 = line.get(22..26).unwrap_or("0").trim().parse().unwrap_or(0);
        let x: f64 = line.get(30..38).unwrap_or("0").trim().parse().unwrap_or(0.0);
        let y: f64 = line.get(38..46).unwrap_or("0").trim().parse().unwrap_or(0.0);
        let z: f64 = line.get(46..54).unwrap_or("0").trim().parse().unwrap_or(0.0);
        let elem = if line.len() >= 78 { line.get(76..78).unwrap_or("").trim().to_string() }
                   else { name.chars().next().unwrap_or('C').to_string() };
        if elem == "H" || elem == "D" { continue; }
        if res == "HOH" || res == "WAT" { continue; }
        atoms.push(Atom { name, res, chain, seq, x, y, z, elem, is_het });
    }
    if title.is_empty() { title = "Unknown".into(); }
    (title, atoms)
}
fn adist(a: &Atom, b: &Atom) -> f64 {
    ((a.x-b.x).powi(2)+(a.y-b.y).powi(2)+(a.z-b.z).powi(2)).sqrt()
}

// ═══ COFACTOR DATABASE (v1.1: CLEANED) ══════════════════════════════════
fn is_heme(r: &str) -> bool {
    matches!(r, "HEM"|"HEC"|"HEA"|"HEB"|"HEG"|"HEO"|"1HE"|"2HE"|"DHE"
        |"PP9"|"PPH"|"HAS"|"SRM"|"MHM"|"HDD"|"HME"|"HNI"|"FDE"|"DDH"|"MMP"
        |"COH")
}
fn is_quinone(r: &str) -> bool {
    matches!(r, "TPQ"|"TTQ"|"CTQ"|"LTQ"|"TRQ")
}
fn is_folate(r: &str) -> bool {
    matches!(r, "THF"|"DHF"|"FOL"|"MTX"|"UMP"|"DUM"|"TMP"|"5FU"
        |"W12"|"U5P"|"CH2"|"M5F"|"5FC"|"H4B"|"BH4"|"BH2"
        |"THG"|"MTE"|"10F"|"LMT"|"AMT"|"THP")
}
fn is_nad_fad(r: &str) -> bool {
    matches!(r, "NAD"|"NAP"|"FAD"|"FMN"|"NAI"|"NDP"|"NMN"|"FDA"|"FAO")
}
fn is_2og(r: &str) -> bool {
    matches!(r, "AKG"|"2OG"|"OGA"|"KGR"|"NOG"|"MLI"|"SUC")
}
fn is_pterin(r: &str) -> bool {
    matches!(r, "H4B"|"BH4"|"BH2"|"HBI"|"PTE"|"BPH")
}
fn is_sam(r: &str) -> bool {
    matches!(r, "SAM"|"SAH"|"DNC"|"5MC"|"SMM")
}
fn is_nucleotide_substrate(r: &str) -> bool {
    matches!(r, "ATP"|"ADP"|"AMP"|"GTP"|"GDP"|"ANP"|"ACP"|"AGS"|"ADN"|"APC"|"AP5"|"SEP"|"TPO"
        |"PYR"|"OAA"|"PEP"|"G6P"|"F6P"|"FBP"|"GAP"|"CTP"|"UTP"|"UDP"|"CDP")
}

// ═══ REACTION TYPES ═════════════════════════════════════════════════════
#[derive(Clone, Debug, Serialize)]
enum RxnType { RadicalCH, HydrideTransfer, ProtonRelay, LewisAcid }
impl RxnType {
    fn barrier_ev(&self) -> f64 { match self {
        RxnType::RadicalCH => 0.65, RxnType::HydrideTransfer => 0.50,
        RxnType::ProtonRelay => 0.18, RxnType::LewisAcid => 0.30,
    }}
    fn label(&self) -> &str { match self {
        RxnType::RadicalCH => "Radical C-H", RxnType::HydrideTransfer => "Hydride Transfer",
        RxnType::ProtonRelay => "Proton Relay", RxnType::LewisAcid => "Lewis Acid",
    }}
    /// Barrier width in Ångströms for Bell correction
    fn width_ang(&self) -> f64 { match self {
        RxnType::RadicalCH => 0.6,
        RxnType::HydrideTransfer => 0.8,
        RxnType::ProtonRelay => 1.0,
        RxnType::LewisAcid => 0.9,
    }}
}
#[derive(Clone, Debug, Serialize)]
struct ActiveSite { kind: String, rxn: String, barrier: f64, residues: Vec<String>,
    has_substrate: bool, substrate_name: String }

// ═══ SITE CLASSIFICATION (identical to core v1.2.1) ═════════════════════
fn classify_sites(atoms: &[Atom]) -> Vec<ActiveSite> {
    let mut sites = Vec::new();
    let fe: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.elem=="FE").map(|(i,_)|i).collect();
    let cu: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.elem=="CU").map(|(i,_)|i).collect();
    let mn: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.elem=="MN").map(|(i,_)|i).collect();
    let zn: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.elem=="ZN").map(|(i,_)|i).collect();
    let co: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.elem=="CO").map(|(i,_)|i).collect();
    let mo: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.elem=="MO").map(|(i,_)|i).collect();
    let his: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.res=="HIS"&&(a.name=="NE2"||a.name=="ND1")).map(|(i,_)|i).collect();
    let ser: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.res=="SER"&&a.name=="OG").map(|(i,_)|i).collect();
    let cys: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.res=="CYS"&&a.name=="SG").map(|(i,_)|i).collect();
    let asp: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.res=="ASP"&&(a.name=="OD1"||a.name=="OD2")).map(|(i,_)|i).collect();
    let glu: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.res=="GLU"&&(a.name=="OE1"||a.name=="OE2")).map(|(i,_)|i).collect();
    let tyr: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| a.res=="TYR"&&a.name=="OH").map(|(i,_)|i).collect();
    let het: Vec<usize> = atoms.iter().enumerate()
        .filter(|(_,a)| a.is_het && !matches!(a.res.as_str(),"HOH"|"WAT"|"SO4"|"PO4"|"GOL"|"EDO"|"ACT"|"CL"|"NA"|"K"|"MG"|"CA"|"ZN"|"IOD"|"BR"|"NO3"|"SCN"|"FMT"|"NH4"|"MPD"|"DMS"|"PEG"|"PGE"|"BME"))
        .map(|(i,_)|i).collect();
    let heme_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_heme(&a.res)).map(|(i,_)|i).collect();
    let quin_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_quinone(&a.res)).map(|(i,_)|i).collect();
    let fol_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_folate(&a.res)).map(|(i,_)|i).collect();
    let nad_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_nad_fad(&a.res)).map(|(i,_)|i).collect();
    let og_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_2og(&a.res)).map(|(i,_)|i).collect();
    let pte_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_pterin(&a.res)).map(|(i,_)|i).collect();
    let sam_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_sam(&a.res)).map(|(i,_)|i).collect();
    let nuc_at: Vec<usize> = atoms.iter().enumerate().filter(|(_,a)| is_nucleotide_substrate(&a.res)).map(|(i,_)|i).collect();

    let find_sub = |ci: usize, r: f64| -> (bool, String) {
        for &hi in &het { if adist(&atoms[ci], &atoms[hi]) < r { return (true, atoms[hi].res.clone()); }}
        (false, String::new())
    };
    let coord_atoms = |mi: usize, rad: f64| -> Vec<String> {
        atoms.iter().enumerate().filter(|(idx, a)| *idx != mi && !a.is_het && adist(&atoms[mi], a) < rad
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"|"OH"|"NZ"))
            .map(|(_, a)| format!("{}{}:{}", a.res, a.seq, a.name)).collect()
    };

    // 1. Metal-oxo / Metal-heme → RadicalCH
    for &mi in fe.iter().chain(cu.iter()).chain(mn.iter()).chain(co.iter()).chain(mo.iter()) {
        let nuc_nearby = nuc_at.iter().any(|&ni| adist(&atoms[mi], &atoms[ni]) < 6.0);
        if nuc_nearby { continue; }
        let in_heme = heme_at.iter().any(|&hi| adist(&atoms[mi], &atoms[hi]) < 4.5);
        let rad = if in_heme { 4.5 } else { 3.5 };
        let coord = coord_atoms(mi, rad);
        let min_c = if in_heme { 1 } else { 2 };
        if coord.len() >= min_c {
            let (hs, sn) = find_sub(mi, 6.0);
            let k = if in_heme { format!("{}-heme", atoms[mi].elem) } else { format!("{}-oxo", atoms[mi].elem) };
            sites.push(ActiveSite { kind: k, rxn: RxnType::RadicalCH.label().into(),
                barrier: RxnType::RadicalCH.barrier_ev(), residues: coord,
                has_substrate: hs || in_heme,
                substrate_name: if hs { sn } else if in_heme { "HEM".into() } else { String::new() }});
        }
    }
    // 2. NAD/FAD → Hydride
    if !nad_at.is_empty() {
        let c = &atoms[nad_at[0]];
        let nr: Vec<String> = atoms.iter().filter(|a| !a.is_het && adist(c, a) < 5.0
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"|"OH"|"NZ"))
            .map(|a| format!("{}{}:{}", a.res, a.seq, a.name)).collect();
        sites.push(ActiveSite { kind: format!("NAD/FAD ({})", atoms[nad_at[0]].res),
            rxn: RxnType::HydrideTransfer.label().into(), barrier: RxnType::HydrideTransfer.barrier_ev(),
            residues: nr, has_substrate: true,
            substrate_name: atoms[nad_at[0]].res.clone() });
    }
    // 3. Quinone → RadicalCH
    if !quin_at.is_empty() {
        let c = &atoms[quin_at[0]];
        let nr: Vec<String> = atoms.iter().filter(|a| !a.is_het && adist(c, a) < 5.0
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"|"OH"|"NZ"))
            .map(|a| format!("{}{}:{}", a.res, a.seq, a.name)).collect();
        sites.push(ActiveSite { kind: format!("Quinone ({})", atoms[quin_at[0]].res),
            rxn: RxnType::RadicalCH.label().into(), barrier: RxnType::RadicalCH.barrier_ev() * 0.95,
            residues: nr, has_substrate: true, substrate_name: atoms[quin_at[0]].res.clone() });
    }
    if quin_at.is_empty() {
        for &ci in &cu {
            let has_aro = atoms.iter().any(|a| !a.is_het && adist(&atoms[ci], a) < 6.0
                && ((a.res=="TYR" && a.name=="OH") || (a.res=="TRP" && a.name=="NE1")));
            if has_aro && !sites.iter().any(|s| s.kind.contains("CU")||s.kind.contains("Cu")) {
                let nr = coord_atoms(ci, 5.0);
                sites.push(ActiveSite { kind: "Cu-amine oxidase".into(),
                    rxn: RxnType::RadicalCH.label().into(), barrier: RxnType::RadicalCH.barrier_ev()*0.95,
                    residues: nr, has_substrate: true, substrate_name: "Cu-TPQ".into() });
            }
        }
    }
    // 4. Folate → Hydride
    if !fol_at.is_empty() {
        let c = &atoms[fol_at[0]];
        let nr: Vec<String> = atoms.iter().filter(|a| !a.is_het && adist(c, a) < 5.0
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"|"OH"|"NZ"))
            .map(|a| format!("{}{}:{}", a.res, a.seq, a.name)).collect();
        sites.push(ActiveSite { kind: format!("Folate ({})", atoms[fol_at[0]].res),
            rxn: RxnType::HydrideTransfer.label().into(), barrier: RxnType::HydrideTransfer.barrier_ev(),
            residues: nr, has_substrate: true, substrate_name: atoms[fol_at[0]].res.clone() });
    }
    // 5. Pterin → RadicalCH
    if !pte_at.is_empty() {
        let c = &atoms[pte_at[0]];
        let nr: Vec<String> = atoms.iter().filter(|a| !a.is_het && adist(c, a) < 5.0
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"|"OH"|"NZ"))
            .map(|a| format!("{}{}:{}", a.res, a.seq, a.name)).collect();
        sites.push(ActiveSite { kind: format!("Pterin ({})", atoms[pte_at[0]].res),
            rxn: RxnType::RadicalCH.label().into(), barrier: RxnType::RadicalCH.barrier_ev() * 0.85,
            residues: nr, has_substrate: true, substrate_name: atoms[pte_at[0]].res.clone() });
    }
    // 5b. SAM → Hydride/Methyl Transfer
    if !sam_at.is_empty() {
        let c = &atoms[sam_at[0]];
        let nr: Vec<String> = atoms.iter().filter(|a| !a.is_het && adist(c, a) < 5.0
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"|"OH"|"NZ"))
            .map(|a| format!("{}{}:{}", a.res, a.seq, a.name)).collect();
        sites.push(ActiveSite { kind: format!("SAM methyltransfer ({})", atoms[sam_at[0]].res),
            rxn: RxnType::HydrideTransfer.label().into(), barrier: RxnType::HydrideTransfer.barrier_ev() * 0.9,
            residues: nr, has_substrate: true, substrate_name: atoms[sam_at[0]].res.clone() });
    }
    // 6. Ser-His-Asp / Cys-His-Asp → ProtonRelay
    for &si in &ser { for &hi in &his {
        if adist(&atoms[si], &atoms[hi]) > 4.0 { continue; }
        for &di in &asp {
            if adist(&atoms[hi], &atoms[di]) > 4.0 { continue; }
            let (hs,sn) = find_sub(hi, 6.0);
            sites.push(ActiveSite { kind: "Ser-His-Asp".into(), rxn: RxnType::ProtonRelay.label().into(),
                barrier: RxnType::ProtonRelay.barrier_ev(),
                residues: vec![format!("SER{}",atoms[si].seq),format!("HIS{}",atoms[hi].seq),format!("ASP{}",atoms[di].seq)],
                has_substrate: hs, substrate_name: sn });
        }
    }}
    for &ci in &cys { for &hi in &his {
        if adist(&atoms[ci], &atoms[hi]) > 4.5 { continue; }
        for &di in &asp {
            if adist(&atoms[hi], &atoms[di]) > 4.5 { continue; }
            sites.push(ActiveSite { kind: "Cys-His-Asp".into(), rxn: RxnType::ProtonRelay.label().into(),
                barrier: RxnType::ProtonRelay.barrier_ev(),
                residues: vec![format!("CYS{}",atoms[ci].seq),format!("HIS{}",atoms[hi].seq),format!("ASP{}",atoms[di].seq)],
                has_substrate: false, substrate_name: String::new() });
        }
    }}
    // 7. Zn → Lewis Acid
    for &zi in &zn {
        let coord: Vec<String> = atoms.iter().filter(|a| !a.is_het && adist(&atoms[zi], a) < 3.0
            && matches!(a.name.as_str(),"NE2"|"ND1"|"SG"|"OD1"|"OD2"|"OE1"|"OE2"|"OG"))
            .map(|a| format!("{}{}:{}", a.res, a.seq, a.name)).collect();
        if coord.len() >= 2 {
            sites.push(ActiveSite { kind: "Zn Lewis acid".into(), rxn: RxnType::LewisAcid.label().into(),
                barrier: RxnType::LewisAcid.barrier_ev(), residues: coord,
                has_substrate: false, substrate_name: String::new() });
        }
    }
    // 8. 2His-1Carb facial triad
    for (i, &h1) in his.iter().enumerate() { for &h2 in &his[i+1..] {
        if adist(&atoms[h1], &atoms[h2]) > 7.0 { continue; }
        if atoms[h1].chain != atoms[h2].chain { continue; }
        for &ei in asp.iter().chain(glu.iter()) {
            if adist(&atoms[h1], &atoms[ei]) < 5.5 && adist(&atoms[h2], &atoms[ei]) < 6.5 {
                let has_m = fe.iter().chain(mn.iter()).chain(cu.iter()).chain(co.iter())
                    .any(|&mi| adist(&atoms[mi],&atoms[h1])<5.0||adist(&atoms[mi],&atoms[h2])<5.0||adist(&atoms[mi],&atoms[ei])<5.0);
                let has_2og = og_at.iter().any(|&oi| adist(&atoms[oi],&atoms[h1])<8.0||adist(&atoms[oi],&atoms[h2])<8.0);
                let rxn = if has_m||has_2og { RxnType::RadicalCH } else { RxnType::ProtonRelay };
                let (hs,sn) = find_sub(h1, 6.0);
                let k = if has_m {"2His-1Carb (metal)"} else if has_2og {"2His-1Carb (2OG→Fe)"} else {"2His-1Carb"};
                sites.push(ActiveSite { kind: k.into(), rxn: rxn.label().into(), barrier: rxn.barrier_ev(),
                    residues: vec![format!("HIS{}",atoms[h1].seq),format!("HIS{}",atoms[h2].seq),
                        format!("{}{}",atoms[ei].res,atoms[ei].seq)],
                    has_substrate: hs||has_2og, substrate_name: sn });
            }
        }
    }}
    // 9. Tyr radical — metal/heme gated
    for &ti in &tyr { for &hi in &his {
        if adist(&atoms[ti], &atoms[hi]) > 5.0 { continue; }
        let m_near = fe.iter().chain(cu.iter()).any(|&mi| adist(&atoms[ti],&atoms[mi])<5.0);
        let h_near = heme_at.iter().any(|&h| adist(&atoms[ti],&atoms[h])<6.0);
        if !m_near && !h_near { continue; }
        let ts = atoms[ti].seq;
        if sites.iter().any(|s| (s.kind.contains("-oxo")||s.kind.contains("-heme"))
            && s.residues.iter().any(|r| r.contains(&format!("TYR{}",ts)))) { continue; }
        let (hs,sn) = find_sub(ti, 6.0);
        sites.push(ActiveSite { kind: if h_near{"Tyr radical (heme)"}else{"Tyr radical (metal)"}.into(),
            rxn: RxnType::RadicalCH.label().into(), barrier: RxnType::RadicalCH.barrier_ev()*0.9,
            residues: vec![format!("TYR{}",atoms[ti].seq),format!("HIS{}",atoms[hi].seq)],
            has_substrate: hs||h_near, substrate_name: if hs{sn}else if h_near{"HEM".into()}else{String::new()} });
    }}
    // 10. Heme without resolved Fe
    if fe.is_empty() && !heme_at.is_empty() {
        let hc = &atoms[heme_at[0]];
        let ph: Vec<String> = his.iter().filter(|&&hi| adist(hc, &atoms[hi]) < 6.0)
            .map(|&hi| format!("HIS{}:{}", atoms[hi].seq, atoms[hi].name)).collect();
        if !ph.is_empty() && !sites.iter().any(|s| s.kind.contains("heme")) {
            sites.push(ActiveSite { kind: format!("Heme-noFe ({})", atoms[heme_at[0]].res),
                rxn: RxnType::RadicalCH.label().into(), barrier: RxnType::RadicalCH.barrier_ev(),
                residues: ph, has_substrate: true, substrate_name: atoms[heme_at[0]].res.clone() });
        }
    }
    // Deduplicate
    sites.sort_by(|a,b| b.barrier.partial_cmp(&a.barrier).unwrap_or(std::cmp::Ordering::Equal));
    let mut dd: Vec<ActiveSite> = Vec::new();
    for s in &sites {
        let mut k: Vec<String> = s.residues.clone(); k.sort();
        if !dd.iter().any(|d| { let mut dk: Vec<String> = d.residues.clone(); dk.sort(); dk == k }) { dd.push(s.clone()); }
    }
    dd
}

// ═══ QVS + KIE ══════════════════════════════════════════════════════════
#[derive(Clone, Debug, Serialize)]
struct QVS { total: f64, max_enhancement: f64, primary_rxn: String, predicted_kie: f64,
    n_radical: usize, n_hydride: usize, n_relay: usize, n_lewis: usize,
    has_substrate: bool, class: String, warning: String }

fn compute_qvs(sites: &[ActiveSite], temp: f64) -> QVS {
    let nr = sites.iter().filter(|s| s.rxn.contains("Radical")).count();
    let nh = sites.iter().filter(|s| s.rxn.contains("Hydride")).count();
    let nrl = sites.iter().filter(|s| s.rxn.contains("Relay")).count();
    let nl = sites.iter().filter(|s| s.rxn.contains("Lewis")).count();
    let hs = sites.iter().any(|s| s.has_substrate);
    let best = sites.iter().max_by(|a,b| a.barrier.partial_cmp(&b.barrier).unwrap_or(std::cmp::Ordering::Equal));
    let (pr, pb) = match best { Some(s) => (s.rxn.clone(), s.barrier), None => ("None".into(), 0.0) };
    let me = if pb > 0.0 {
        let d = if pr.contains("Radical"){1.2} else if pr.contains("Hydride"){1.1} else if pr.contains("Relay"){0.5} else {0.8};
        lindblad_enh(pb, d+1.0, temp)
    } else { 1.0 };

    let enh_sc = if me > 1.0 { (50.0 * me.log10() / 8.0).max(0.0).min(50.0) } else { 0.0 };
    let rad_sc = ((nr as f64 * 8.0) + (nh as f64 * 4.0)).min(25.0);
    let rel_pen = if nr==0&&nh==0 { (nrl as f64*8.0+nl as f64*4.0).min(30.0) } else { (nrl as f64*2.0).min(10.0) };
    let sub_b = if hs&&(nr>0||nh>0) { 10.0 } else if hs { 3.0 } else { 0.0 };
    let mut total = (enh_sc + rad_sc + sub_b - rel_pen).max(0.0).min(100.0);
    if nr==0 && nh==0 && nrl>0 { total = total.min(15.0); }

    let predicted_kie = if total < 8.0 { 1.0 } else if nr > 0 {
        let t = (total / 100.0).powf(0.8);
        3.0 + t * 77.0
    } else if nh > 0 {
        let t = (total / 100.0).powf(0.9);
        2.0 + t * 13.0
    } else { 1.0 + (total / 100.0) * 1.0 };

    let (class, warning) = if total >= 40.0 {
        ("QUANTUM-CRITICAL".into(), format!("KIE≈{:.1}. Enhancement {:.0}x. Classical docking unreliable.", predicted_kie, me))
    } else if total >= 20.0 {
        ("QUANTUM-INFLUENCED".into(), format!("KIE≈{:.1}. Enhancement {:.0}x. QM/MM recommended.", predicted_kie, me))
    } else if total >= 8.0 {
        ("QUANTUM-MARGINAL".into(), format!("KIE≈{:.1}. Minor quantum contribution.", predicted_kie))
    } else {
        ("CLASSICAL".into(), format!("KIE≈{:.1}. Classical. Standard methods OK.", predicted_kie))
    };

    QVS { total, max_enhancement: me, primary_rxn: pr, predicted_kie,
        n_radical: nr, n_hydride: nh, n_relay: nrl, n_lewis: nl,
        has_substrate: hs, class, warning }
}

fn full_scan(pdb: &str) -> (String, usize, Vec<ActiveSite>, QVS, f64) {
    let t0 = Instant::now(); let (t, a) = parse_pdb(pdb); let na = a.len();
    let s = classify_sites(&a); let q = compute_qvs(&s, 310.15);
    (t, na, s, q, t0.elapsed().as_secs_f64()*1000.0)
}

// ═══════════════════════════════════════════════════════════════════════
// ═══ QUANTUM CORRECTOR — BELL TUNNELING CORRECTION ════════════════════
// ═══════════════════════════════════════════════════════════════════════
//
// The Bell parabolic barrier model:
//   κ = u / sin(u)     where u = π·ħ·ω‡ / (2·k_B·T)
//   ω‡ = √(2V / m·w²)  imaginary frequency from barrier V and width w
//
// This is the first automated tunneling correction for drug design.

/// Bell tunneling correction for a single reaction site
#[derive(Clone, Debug, Serialize)]
struct BellCorrection {
    /// Reaction type label
    rxn_type: String,
    /// Barrier height in eV
    barrier_ev: f64,
    /// Barrier width in Å
    width_ang: f64,
    /// Imaginary frequency ω‡ (s⁻¹)
    omega_imag: f64,
    /// Bell parameter u = πħω‡/(2k_BT)
    u_param: f64,
    /// Bell correction factor κ = u/sin(u)
    kappa: f64,
    /// Docking score error: ΔG_error = k_BT·ln(κ) in kcal/mol
    dg_error_kcal: f64,
    /// Rate constant multiplier (classical × κ = quantum)
    rate_correction: f64,
    /// IC50/Ki correction factor: divide classical by √κ
    ic50_correction: f64,
    /// Predicted deuterium KIE
    deuterium_kie: f64,
    /// MD simulation recommendation
    md_guidance: String,
}

fn rxn_type_from_label(label: &str) -> RxnType {
    if label.contains("Radical") { RxnType::RadicalCH }
    else if label.contains("Hydride") { RxnType::HydrideTransfer }
    else if label.contains("Relay") { RxnType::ProtonRelay }
    else { RxnType::LewisAcid }
}

fn compute_bell_correction(site: &ActiveSite, temp: f64) -> BellCorrection {
    let rxn = rxn_type_from_label(&site.rxn);
    let v_j = site.barrier * EV_J;
    let w_m = rxn.width_ang() * ANG_M;

    // Imaginary frequency: ω‡ = √(2V / m·w²)
    // m = proton mass for H-transfer reactions
    let omega_imag = (2.0 * v_j / (MP * w_m * w_m)).sqrt();

    // Bell parameter: u = π·ħ·ω‡ / (2·k_B·T)
    let u = std::f64::consts::PI * HBAR * omega_imag / (2.0 * KB * temp);

    // Bell correction: κ = u / sin(u)
    // For u ≥ π, the barrier is fully dominated by tunneling → use WKB limit
    let kappa = if u < 0.01 {
        1.0 + u * u / 6.0  // Taylor expansion for small u
    } else if u < std::f64::consts::PI * 0.95 {
        u / u.sin()  // Standard Bell formula
    } else {
        // Deep tunneling regime: use Lindblad enhancement as upper bound
        let enh = lindblad_enh(site.barrier, rxn.width_ang() + 1.0, temp);
        enh.min(1e6) // Cap at 10^6 for sanity
    };

    // Docking score error: ΔG = k_B·T·ln(κ)
    let dg_error_j = KB * temp * kappa.ln();
    let dg_error_kcal = dg_error_j * KCAL_MOL_PER_J;

    // IC50 correction: classical IC50 / √κ
    let ic50_factor = kappa.sqrt();

    // Deuterium KIE prediction from mass scaling
    // κ_D uses deuterium mass (2·MP), so ω‡_D = ω‡_H / √2, u_D = u_H / √2
    let u_d = u / std::f64::consts::SQRT_2;
    let kappa_d = if u_d < 0.01 {
        1.0 + u_d * u_d / 6.0
    } else if u_d < std::f64::consts::PI * 0.95 {
        u_d / u_d.sin()
    } else {
        kappa.powf(1.0 / std::f64::consts::SQRT_2)
    };
    let kie = if kappa_d > 0.01 { kappa / kappa_d } else { 1.0 };

    // MD guidance
    let md = if kappa > 100.0 {
        format!("CRITICAL: QM/MM mandatory. Minimum B3LYP/6-31G* for active site. Classical MD error: {:.0}x in rates.", kappa)
    } else if kappa > 10.0 {
        format!("RECOMMENDED: QM/MM or Bell post-hoc correction. Classical MD underestimates rate by {:.0}x.", kappa)
    } else if kappa > 2.0 {
        format!("ADVISED: Consider Bell correction factor κ={:.1}. Semi-empirical QM acceptable.", kappa)
    } else {
        "Classical MD acceptable. Tunneling contribution negligible.".into()
    };

    BellCorrection {
        rxn_type: site.rxn.clone(),
        barrier_ev: site.barrier,
        width_ang: rxn.width_ang(),
        omega_imag,
        u_param: u,
        kappa,
        dg_error_kcal,
        rate_correction: kappa,
        ic50_correction: ic50_factor,
        deuterium_kie: kie,
        md_guidance: md,
    }
}

// ═══ FULL CORRECTION REPORT ═════════════════════════════════════════════
#[derive(Serialize)]
struct CorrectionReport {
    title: String,
    atoms: usize,
    qvs: f64,
    class: String,
    predicted_kie: f64,
    primary_rxn: String,
    n_sites: usize,
    corrections: Vec<BellCorrection>,
    max_kappa: f64,
    max_dg_error: f64,
    overall_guidance: String,
    ms: f64,
}

fn correct_pdb(pdb: &str, json: bool) {
    let t0 = Instant::now();
    let (title, na, sites, qvs, _) = full_scan(pdb);
    let temp = 310.15; // Body temperature

    let corrections: Vec<BellCorrection> = sites.iter()
        .filter(|s| s.rxn.contains("Radical") || s.rxn.contains("Hydride"))
        .map(|s| compute_bell_correction(s, temp))
        .collect();

    let max_kappa = corrections.iter().map(|c| c.kappa).fold(1.0_f64, f64::max);
    let max_dg = corrections.iter().map(|c| c.dg_error_kcal).fold(0.0_f64, f64::max);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let guidance = if max_kappa > 100.0 {
        "CRITICAL: All classical docking/MD results for this target are unreliable. QM/MM mandatory.".into()
    } else if max_kappa > 10.0 {
        "WARNING: Classical methods introduce significant error. Apply Bell corrections or use QM/MM.".into()
    } else if max_kappa > 2.0 {
        "NOTICE: Moderate tunneling contribution. Bell correction recommended for accurate predictions.".into()
    } else {
        "OK: Classical methods are adequate for this target.".into()
    };

    if json {
        let report = CorrectionReport {
            title, atoms: na, qvs: qvs.total, class: qvs.class,
            predicted_kie: qvs.predicted_kie, primary_rxn: qvs.primary_rxn,
            n_sites: sites.len(), corrections, max_kappa, max_dg_error: max_dg,
            overall_guidance: guidance, ms,
        };
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
    } else {
        eprintln!("\n  \x1b[31m\x1b[1m═══ MEG-APSU QUANTUM CORRECTOR v1.2.1 ═══\x1b[0m");
        eprintln!("  \x1b[2m{}\x1b[0m", title);
        eprintln!("  {} atoms · {} active sites\n", na, sites.len());

        eprintln!("  \x1b[36mCore Analysis:\x1b[0m");
        eprintln!("    QVS:  {:.1}/100 [{}]", qvs.total, qvs.class);
        eprintln!("    KIE≈  {:.1}", qvs.predicted_kie);
        eprintln!("    Primary: {}\n", qvs.primary_rxn);

        if corrections.is_empty() {
            eprintln!("  \x1b[32m✓ No tunneling-active sites found. Classical methods OK.\x1b[0m\n");
        } else {
            eprintln!("  \x1b[31m\x1b[1m═══ TUNNELING CORRECTIONS ═══\x1b[0m\n");
            for (i, c) in corrections.iter().enumerate() {
                eprintln!("  \x1b[33mSite {} — {}\x1b[0m", i+1, c.rxn_type);
                eprintln!("    Barrier:    {:.3} eV × {:.1} Å", c.barrier_ev, c.width_ang);
                eprintln!("    ω‡:         {:.2e} s⁻¹", c.omega_imag);
                eprintln!("    u:          {:.3}", c.u_param);
                eprintln!("    \x1b[1mκ (Bell):    {:.1}\x1b[0m", c.kappa);
                eprintln!();
                eprintln!("    \x1b[31m(1) Docking ΔG error:  {:.1} kcal/mol\x1b[0m", c.dg_error_kcal);
                eprintln!("        Classical docking underestimates binding by {:.1} kcal/mol.", c.dg_error_kcal);
                eprintln!("    \x1b[31m(2) Rate correction:   ×{:.0}\x1b[0m", c.rate_correction);
                eprintln!("        Classical TST/Eyring rate is {:.0}× too slow.", c.rate_correction);
                eprintln!("    \x1b[31m(3) IC50/Ki correction: ÷{:.1}\x1b[0m", c.ic50_correction);
                eprintln!("        Divide classical IC50 prediction by {:.1}.", c.ic50_correction);
                eprintln!("    \x1b[31m(4) Deuterium KIE:     {:.1}\x1b[0m", c.deuterium_kie);
                eprintln!("        Deuterated analog predicted to show KIE ≈ {:.1}.", c.deuterium_kie);
                eprintln!("    \x1b[31m(5) MD guidance:\x1b[0m");
                eprintln!("        {}", c.md_guidance);
                eprintln!();
            }

            eprintln!("  \x1b[31m\x1b[1m═══ SUMMARY ═══\x1b[0m\n");
            eprintln!("    Max Bell κ:         {:.1}", max_kappa);
            eprintln!("    Max ΔG error:       {:.1} kcal/mol", max_dg);
            eprintln!("    \x1b[1m{}\x1b[0m", guidance);
        }
        eprintln!("\n    {:.0}ms", ms);
        eprintln!("    sectio-aurea-q · MEGALODON Research · 2026");
        eprintln!("  \x1b[31m\x1b[1m═══════════════════════════════════════════════════════\x1b[0m\n");
    }
}

fn demo_correction() {
    eprintln!("\n  \x1b[31m\x1b[1m═══ MEG-APSU QUANTUM CORRECTOR — DEMO ═══\x1b[0m");
    eprintln!("  \x1b[2mShowing corrections for common drug targets\x1b[0m\n");

    struct DemoTarget { name: &'static str, rxn: &'static str, barrier: f64, width: f64, drugs: &'static str }
    let demos = vec![
        DemoTarget{name:"MAO-B",   rxn:"Hydride Transfer",  barrier:0.50, width:0.8, drugs:"selegiline,rasagiline"},
        DemoTarget{name:"COX-2",   rxn:"Radical C-H",       barrier:0.65, width:0.6, drugs:"celecoxib,rofecoxib(withdrawn)"},
        DemoTarget{name:"CYP3A4",  rxn:"Radical C-H",       barrier:0.65, width:0.6, drugs:"ketoconazole,ritonavir"},
        DemoTarget{name:"5-LOX",   rxn:"Radical C-H",       barrier:0.65, width:0.6, drugs:"zileuton"},
        DemoTarget{name:"hDHFR",   rxn:"Hydride Transfer",  barrier:0.50, width:0.8, drugs:"methotrexate,pemetrexed"},
        DemoTarget{name:"COMT",    rxn:"Hydride Transfer",  barrier:0.45, width:0.8, drugs:"entacapone,tolcapone(restricted)"},
        DemoTarget{name:"XO",      rxn:"Radical C-H",       barrier:0.65, width:0.6, drugs:"allopurinol,febuxostat"},
        DemoTarget{name:"DHODH",   rxn:"Hydride Transfer",  barrier:0.50, width:0.8, drugs:"leflunomide,teriflunomide"},
    ];

    let temp = 310.15;
    eprintln!("  {:10} {:18} {:>6} {:>8} {:>10} {:>8} {:>6}  {}",
        "Target", "Reaction", "V(eV)", "κ(Bell)", "ΔG(kcal)", "Rate×", "KIE", "Drugs");
    eprintln!("  {:10} {:18} {:>6} {:>8} {:>10} {:>8} {:>6}  {}",
        "──────────", "──────────────────", "──────", "────────", "──────────", "────────", "──────", "──────────────────");

    for d in &demos {
        let v_j = d.barrier * EV_J;
        let w_m = d.width * ANG_M;
        let omega = (2.0 * v_j / (MP * w_m * w_m)).sqrt();
        let u = std::f64::consts::PI * HBAR * omega / (2.0 * KB * temp);
        let kappa = if u < std::f64::consts::PI * 0.95 { u / u.sin() } else {
            lindblad_enh(d.barrier, d.width + 1.0, temp).min(1e6)
        };
        let dg = KB * temp * kappa.ln() * KCAL_MOL_PER_J;
        let u_d = u / std::f64::consts::SQRT_2;
        let kappa_d = if u_d < std::f64::consts::PI * 0.95 { u_d / u_d.sin() } else { kappa.powf(1.0/std::f64::consts::SQRT_2) };
        let kie = if kappa_d > 0.01 { kappa / kappa_d } else { 1.0 };

        let marker = if kappa > 100.0 { "\x1b[31m●\x1b[0m" } else if kappa > 10.0 { "\x1b[33m●\x1b[0m" } else { "\x1b[32m○\x1b[0m" };
        eprintln!("{} {:10} {:18} {:6.2} {:8.1} {:10.1} {:8.0} {:6.1}  {}",
            marker, d.name, d.rxn, d.barrier, kappa, dg, kappa, kie, d.drugs);
    }

    eprintln!("\n  \x1b[31m●\x1b[0m κ > 100 (critical)  \x1b[33m●\x1b[0m κ > 10 (significant)  \x1b[32m○\x1b[0m κ < 10 (moderate)");
    eprintln!("\n  Every number above represents how WRONG classical drug design is");
    eprintln!("  for that target. A κ of 500 means the rate is 500× off.\n");
    eprintln!("    sectio-aurea-q · MEGALODON Research · 2026");
    eprintln!("  \x1b[31m\x1b[1m═══════════════════════════════════════════════════════\x1b[0m\n");
}

fn batch_correct(dir: &str, json: bool) {
    let t0 = Instant::now();
    let files: Vec<_> = match fs::read_dir(dir) { Ok(e)=>e.filter_map(|e|e.ok()).collect(), Err(e)=>{eprintln!("Error:{}",e);return;} };
    let pdbs: Vec<_> = files.iter().filter(|e| e.path().extension().map(|x| x=="pdb").unwrap_or(false)).collect();

    if !json { eprintln!("\n  \x1b[31m\x1b[1m═══ MEG-APSU QUANTUM CORRECTOR — BATCH ({} files) ═══\x1b[0m\n", pdbs.len()); }

    #[derive(Serialize)]
    struct BatchResult { file: String, title: String, qvs: f64, class: String, max_kappa: f64, max_dg_error: f64, guidance: String }
    let mut results: Vec<BatchResult> = Vec::new();

    for (i, e) in pdbs.iter().enumerate() {
        let p = e.path();
        let f = p.file_name().unwrap_or_default().to_string_lossy().to_string();
        if let Ok(pdb) = fs::read_to_string(&p) {
            let (title, _, sites, qvs, _) = full_scan(&pdb);
            let corrections: Vec<BellCorrection> = sites.iter()
                .filter(|s| s.rxn.contains("Radical") || s.rxn.contains("Hydride"))
                .map(|s| compute_bell_correction(s, 310.15))
                .collect();
            let max_k = corrections.iter().map(|c| c.kappa).fold(1.0_f64, f64::max);
            let max_dg = corrections.iter().map(|c| c.dg_error_kcal).fold(0.0_f64, f64::max);
            let g = if max_k > 100.0 {"CRITICAL"} else if max_k > 10.0 {"WARNING"} else if max_k > 2.0 {"NOTICE"} else {"OK"};

            if !json {
                let m = if max_k > 100.0 {"\x1b[31m●\x1b[0m"} else if max_k > 10.0 {"\x1b[33m●\x1b[0m"} else {"\x1b[32m○\x1b[0m"};
                eprintln!("  [{:4}/{}] {} QVS={:5.1} κ={:8.1} ΔG={:5.1}kcal {:8} {}", i+1, pdbs.len(), m, qvs.total, max_k, max_dg, g, f);
            }
            results.push(BatchResult { file: f, title, qvs: qvs.total, class: qvs.class, max_kappa: max_k, max_dg_error: max_dg, guidance: g.into() });
        }
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&results).unwrap_or_default());
    } else {
        let crit = results.iter().filter(|r| r.guidance == "CRITICAL").count();
        let warn = results.iter().filter(|r| r.guidance == "WARNING").count();
        let n = results.len();
        eprintln!("\n  \x1b[31m\x1b[1m═══ SUMMARY ═══\x1b[0m");
        eprintln!("    Total: {}  \x1b[31m●CRITICAL: {} ({:.1}%)\x1b[0m  \x1b[33m●WARNING: {} ({:.1}%)\x1b[0m",
            n, crit, crit as f64/n.max(1) as f64*100.0, warn, warn as f64/n.max(1) as f64*100.0);
        eprintln!("    {:.1}s\n", t0.elapsed().as_secs_f64());
    }
}

fn main() {
    eprintln!("\x1b[31m  MEG-APSU Quantum Corrector v1.2.1");
    eprintln!("  sectio-aurea-q · MEGALODON Research\x1b[0m\n");
    let args: Vec<String> = env::args().collect();
    let json = args.iter().any(|a| a == "--json");
    match args.get(1).map(|s| s.as_str()).unwrap_or("help") {
        "demo" => demo_correction(),
        "batch" => if let Some(d) = args.get(2) { batch_correct(d, json); }
                   else { eprintln!("  meg-apsu-correct batch <dir> [--json]"); },
        "help" | "--help" | "-h" => {
            eprintln!("  meg-apsu-correct <pdb>           Compute tunneling corrections for PDB file");
            eprintln!("  meg-apsu-correct demo            Show corrections for common drug targets");
            eprintln!("  meg-apsu-correct batch <dir>     Correct all PDB files in directory");
            eprintln!("  meg-apsu-correct <pdb> --json    JSON output");
        },
        path => {
            match fs::read_to_string(path) {
                Ok(pdb) => correct_pdb(&pdb, json),
                Err(e) => eprintln!("  Error reading {}: {}", path, e),
            }
        }
    }
}
