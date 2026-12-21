// SPDX-License-Identifier: Apache-2.0
//! The numpy semantics the reference's decoders depend on, bit for bit
//! (spike S8):
//!
//! - `np.add.reduce` over a contiguous run is numpy's pairwise sum (8
//!   accumulators, blocks of 128), started from the identity 0;
//! - `argmax`/`argmin` return the first extreme index, and a NaN counts as
//!   the extreme (numpy returns the first NaN); `max` propagates NaN;
//! - NEP 50: a Python float with a float32 array stays float32, float32
//!   with a float64 array becomes float64.
//!
//! Also the reference's own helpers built on them: `log_softmax`,
//! `bio_constraints`, `viterbi`, `bio_spans`, and the tree decoder
//! (`_cycle`, `_chu_liu_edmonds`, `tree_heads`, `decode_trees`).

/// numpy's `pairwise_sum` (`loops_utils.h`) over `a`, accumulating in `T`
/// (float32 arrays accumulate in float32).
fn pairwise_t<T: Copy + Default + std::ops::Add<Output = T>>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        let mut res = T::default();
        for &x in a {
            res = res + x;
        }
        res
    } else if n <= 128 {
        let mut r = [T::default(); 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc = *acc + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_t(&a[..n2]) + pairwise_t(&a[n2..])
    }
}

/// numpy's `pairwise_sum` over a float64 run.
pub fn pairwise(a: &[f64]) -> f64 {
    pairwise_t(a)
}

/// `np.add.reduce` of a contiguous float32 run: pairwise in float32, from
/// the identity 0.
pub fn sum_f32(a: &[f32]) -> f32 {
    0.0f32 + pairwise_t(a)
}

/// `x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)` over
/// float32 rows of width `d`.
pub fn unit_rows(x: &[f32], d: usize) -> Vec<f32> {
    if d == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let sq: Vec<f32> = row.iter().map(|&v| v * v).collect();
        let n = sum_f32(&sq).sqrt();
        // np.maximum propagates NaN
        let n = if n.is_nan() || n >= 1e-6 { n } else { 1e-6 };
        out.extend(row.iter().map(|&v| v / n));
    }
    out
}

/// `np.sum` of a contiguous 1-D float64 array.
pub fn sum(a: &[f64]) -> f64 {
    let mut io = 0.0f64;
    io += pairwise(a);
    io
}

/// `argmax` of a float slice: the first maximum, or the first NaN.
/// An empty slice gives 0 (numpy raises; callers never pass one).
pub fn argmax<T: Copy + PartialOrd>(a: &[T]) -> usize {
    #[allow(clippy::eq_op)]
    let is_nan = |x: T| x != x;
    let mut best = 0;
    for i in 0..a.len() {
        if is_nan(a[i]) {
            return i;
        }
        if a[i] > a[best] {
            best = i;
        }
    }
    best
}

/// `argmax` of a boolean slice: the first `true`, else 0.
pub fn argmax_bool(a: &[bool]) -> usize {
    a.iter().position(|&x| x).unwrap_or(0)
}

/// `max` of a float64 slice with numpy's NaN propagation (`-inf` when empty,
/// where numpy raises; callers never pass one).
pub fn max(a: &[f64]) -> f64 {
    a.get(argmax(a)).copied().unwrap_or(f64::NEG_INFINITY)
}

/// `log_softmax` of one row: float64 inside, float32 out.
pub fn log_softmax_row(x: &[f32]) -> Vec<f32> {
    let x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let m = max(&x);
    let e: Vec<f64> = x.iter().map(|&v| (v - m).exp()).collect();
    let l = sum(&e).ln();
    #[allow(clippy::cast_possible_truncation)]
    x.iter().map(|&v| (v - m - l) as f32).collect()
}

/// `log_softmax` over the last axis of a row-major `[rows, cols]` matrix.
pub fn log_softmax(x: &[f32], cols: usize) -> Vec<f32> {
    if cols == 0 {
        return Vec::new();
    }
    x.chunks(cols).flat_map(log_softmax_row).collect()
}

/// `bio_constraints`: allowed transitions `[from][to]` and allowed starts.
pub fn bio_constraints<S: AsRef<str>>(tags: &[S]) -> (Vec<Vec<bool>>, Vec<bool>) {
    let c = tags.len();
    let mut allowed = vec![vec![true; c]; c];
    let mut start = vec![true; c];
    for (j, t) in tags.iter().enumerate() {
        let t = t.as_ref();
        if let Some(rest) = t.strip_prefix("I-") {
            start[j] = false;
            let b = format!("B-{rest}");
            for (i, s) in tags.iter().enumerate() {
                let s = s.as_ref();
                allowed[i][j] = s == b || s == t;
            }
        }
    }
    (allowed, start)
}

const NEGV: f64 = -1e9;

/// `viterbi` over `logp` (`[T, C]` row-major float32). `keep`, when given,
/// sets the disallowed cells to `-1e9` first (float32, as the reference
/// writes into its float32 copy).
pub fn viterbi(
    logp: &[f32],
    c: usize,
    allowed: &[Vec<bool>],
    start: &[bool],
    keep: Option<&[bool]>,
) -> Vec<usize> {
    Viterbi::new(c, allowed, start).run(logp, keep)
}

/// [`viterbi`] with its transitions prepared once, for many sequences over
/// the same tags (SRL decodes one per predicate).
#[derive(Debug)]
pub struct Viterbi {
    c: usize,
    start: Vec<bool>,
    trans: Vec<Vec<f64>>,
    /// (allowed rows, columns): columns with the same allowed pattern share
    /// their argmax (BIO: every B-* and O column is all allowed, each I-X
    /// column allows two)
    groups: Vec<(Vec<usize>, Vec<usize>)>,
}

impl Viterbi {
    /// Transitions and column groups of `allowed` (`[from][to]`) and `start`.
    pub fn new(c: usize, allowed: &[Vec<bool>], start: &[bool]) -> Self {
        let trans: Vec<Vec<f64>> = allowed
            .iter()
            .map(|r| r.iter().map(|&a| if a { 0.0 } else { NEGV }).collect())
            .collect();
        let mut groups: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        #[allow(clippy::needless_range_loop)] // column j across the rows
        for j in 0..c {
            let rows: Vec<usize> = (0..c).filter(|&i| allowed[i][j]).collect();
            match groups.iter_mut().find(|g| g.0 == rows) {
                Some(g) => g.1.push(j),
                None => groups.push((rows, vec![j])),
            }
        }
        Self {
            c,
            start: start.to_vec(),
            trans,
            groups,
        }
    }

    /// The best path over `logp`; see [`viterbi`].
    pub fn run(&self, logp: &[f32], keep: Option<&[bool]>) -> Vec<usize> {
        let (c, start, trans) = (self.c, &self.start, &self.trans);
        if c == 0 || logp.is_empty() {
            return Vec::new();
        }
        #[allow(clippy::cast_possible_truncation)]
        let negv32 = NEGV as f32;
        let lp: Vec<f32> = match keep {
            Some(k) => logp
                .iter()
                .zip(k)
                .map(|(&v, &ok)| if ok { v } else { negv32 })
                .collect(),
            None => logp.to_vec(),
        };
        let t_len = lp.len() / c;
        // np.where(start, lp[0], NEGV) stays float32 (NEP 50); `cand` is float64
        let mut score: Vec<f64> = (0..c)
            .map(|j| f64::from(if start[j] { lp[j] } else { negv32 }))
            .collect();
        let mut back = vec![0usize; t_len * c];
        let mut col = vec![0.0f64; c];
        let mut ns = vec![0.0f64; c];
        for t in 1..t_len {
            let nan = score.iter().any(|v| v.is_nan());
            // without a NaN, argmax(score) is also every all-allowed
            // column's argmax (adding 0.0 changes no comparison)
            let top_i = argmax(&score);
            let top = score[top_i];
            for (rows, cols) in &self.groups {
                let j0 = cols[0];
                // argmax over i of score[i] + trans[i][j0], first index on ties
                let b = if !nan && rows.len() == c {
                    top_i
                } else if let Some(&first) = rows.first().filter(|_| !nan) {
                    // allowed rows add 0.0 exactly; a disallowed row adds
                    // -1e9 and, rounding being monotonic, stays at or below
                    // top + -1e9: when that is below the best allowed value
                    // no disallowed row can win or tie
                    let mut b = first;
                    for &i in rows {
                        if score[i] > score[b] {
                            b = i;
                        }
                    }
                    if top + NEGV < score[b] {
                        b
                    } else {
                        for i in 0..c {
                            col[i] = score[i] + trans[i][j0];
                        }
                        argmax(&col)
                    }
                } else {
                    for i in 0..c {
                        col[i] = score[i] + trans[i][j0];
                    }
                    argmax(&col)
                };
                for &j in cols {
                    back[t * c + j] = b;
                    ns[j] = (score[b] + trans[b][j]) + f64::from(lp[t * c + j]);
                }
            }
            std::mem::swap(&mut score, &mut ns);
        }
        let mut path = vec![0usize; t_len];
        path[t_len - 1] = argmax(&score);
        for t in (1..t_len).rev() {
            path[t - 1] = back[t * c + path[t]];
        }
        path
    }
}

/// `bio_spans`: `(type, start, end_exclusive)` from BIO tags.
pub fn bio_spans<S: AsRef<str>>(tags: &[S]) -> Vec<(String, usize, usize)> {
    let mut spans = Vec::new();
    let mut cur: Option<String> = None;
    let mut start = 0usize;
    for i in 0..=tags.len() {
        let t = tags.get(i).map_or("O", AsRef::as_ref);
        if !t.starts_with("I-") {
            if let Some(c) = cur.take() {
                spans.push((c, start, i));
            }
            cur = t.strip_prefix("B-").map(str::to_string);
            start = i;
        } else if cur.is_none() {
            cur = Some(t[2..].to_string());
            start = i;
        }
    }
    spans
}

/// A square float64 matrix, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Mat {
    n: usize,
    v: Vec<f64>,
}

impl Mat {
    /// An `n x n` matrix filled with `x`.
    pub fn full(n: usize, x: f64) -> Self {
        Self {
            n,
            v: vec![x; n * n],
        }
    }

    /// Side length.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Cell `(i, j)`.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.n + j]
    }

    /// Sets cell `(i, j)`.
    pub fn set(&mut self, i: usize, j: usize, x: f64) {
        self.v[i * self.n + j] = x;
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.v[i * self.n..(i + 1) * self.n]
    }

    fn fill_diagonal(&mut self, x: f64) {
        for d in 0..self.n {
            self.set(d, d, x);
        }
    }
}

/// `_cycle`: the first cycle among `heads` (index 0 is the root), if any.
fn cycle(heads: &[i64]) -> Option<Vec<usize>> {
    let mut state = vec![0u8; heads.len()];
    for st in 1..heads.len() {
        let mut path: Vec<usize> = Vec::new();
        let mut j = st;
        let mut jj = i64::try_from(st).unwrap_or(0);
        while jj > 0 && state[j] == 0 {
            state[j] = 1;
            path.push(j);
            jj = heads[j];
            j = usize::try_from(jj).unwrap_or(0);
        }
        if jj > 0 && state[j] == 1 {
            let k = path.iter().position(|&p| p == j).unwrap_or(0);
            return Some(path[k..].to_vec());
        }
        for &k in &path {
            state[k] = 2;
        }
    }
    None
}

fn idx(x: usize) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

/// numpy's `max` over an iterator: the first NaN if any, else the largest
/// (the first of equal values). `-inf` when empty.
fn fold_max(it: impl Iterator<Item = f64>) -> f64 {
    let mut m = f64::NEG_INFINITY;
    let mut first = true;
    for x in it {
        if x.is_nan() {
            return x;
        }
        if first || x > m {
            m = x;
            first = false;
        }
    }
    m
}

/// numpy's `argmax` over an iterator (see [`argmax`]).
fn fold_argmax(it: impl Iterator<Item = f64>) -> usize {
    let mut best = 0;
    let mut m = f64::NEG_INFINITY;
    for (i, x) in it.enumerate() {
        if x.is_nan() {
            return i;
        }
        if i == 0 || x > m {
            m = x;
            best = i;
        }
    }
    best
}

/// `_chu_liu_edmonds`: the maximum spanning arborescence rooted at 0 of
/// `s[dependent][head]`.
///
/// The reference contracts one cycle per level into a new matrix and takes
/// every row's argmax again: O(n³). This runs the same contractions in the
/// same order with the same ties, without building the matrices:
/// - a node keeps an id for life; a contracted node gets the next id and
///   stores its row (best edge out of the cycle into each node) and column
///   (best edge from each node into the cycle), looked up by id;
/// - a row whose best head is outside the cycle keeps it: the new node's
///   value in that row is a maximum over cycle columns, so no larger than
///   the row's maximum, and it comes last, so the first maximum stays first;
///   only rows that pointed into the cycle, and the new node's, are scanned.
///
/// A NaN anywhere takes the reference form ([`cle_reference`]), whose
/// NaN-first argmax this reasoning does not cover.
pub fn chu_liu_edmonds(s: &Mat) -> Vec<i64> {
    let n = s.n();
    if n == 0 {
        return Vec::new();
    }
    if s.v.iter().any(|v| v.is_nan()) {
        return cle_reference(s);
    }
    struct Level {
        cyc: Vec<usize>,
        held: Vec<f64>,
        cyc_heads: Vec<usize>,
        rest: Vec<usize>,
        x: usize,
    }
    // dep[x - n][b] = s(x, b); head[x - n][a] = s(a, x), for contracted x
    let mut dep: Vec<Vec<f64>> = Vec::new();
    let mut head: Vec<Vec<f64>> = Vec::new();
    let val = |dep: &Vec<Vec<f64>>, head: &Vec<Vec<f64>>, a: usize, b: usize| -> f64 {
        if a == b {
            f64::NEG_INFINITY
        } else if a < n && b < n {
            s.get(a, b)
        } else if a > b {
            dep[a - n][b]
        } else {
            head[b - n][a]
        }
    };
    let mut alive: Vec<usize> = (0..n).collect();
    let mut best: Vec<usize> = (0..n).map(|i| argmax(s.row(i))).collect();
    let mut pos: Vec<usize> = (0..n).collect();
    let mut levels: Vec<Level> = Vec::new();
    loop {
        let heads: Vec<i64> = alive
            .iter()
            .enumerate()
            .map(|(k, &id)| if k == 0 { -1 } else { idx(pos[best[id]]) })
            .collect();
        let Some(cyc_pos) = cycle(&heads) else {
            break;
        };
        let cyc: Vec<usize> = cyc_pos.iter().map(|&k| alive[k]).collect();
        let cyc_heads: Vec<usize> = cyc.iter().map(|&i| best[i]).collect();
        let held: Vec<f64> = cyc
            .iter()
            .zip(&cyc_heads)
            .map(|(&i, &h)| val(&dep, &head, i, h))
            .collect();
        let mut in_cyc = vec![false; n + levels.len() + 1];
        for &i in &cyc {
            in_cyc[i] = true;
        }
        let rest: Vec<usize> = alive.iter().copied().filter(|&i| !in_cyc[i]).collect();
        let x = n + levels.len();
        let mut d = vec![f64::NEG_INFINITY; x + 1];
        let mut h = vec![f64::NEG_INFINITY; x + 1];
        for &b in &rest {
            d[b] = fold_max(
                cyc.iter()
                    .zip(&held)
                    .map(|(&i, &hv)| val(&dep, &head, i, b) - hv),
            );
            h[b] = fold_max(cyc.iter().map(|&j| val(&dep, &head, b, j)));
        }
        dep.push(d);
        head.push(h);
        let mut next = rest.clone();
        next.push(x);
        if pos.len() <= x {
            pos.resize(x + 1, 0);
            best.resize(x + 1, 0);
        }
        for (k, &id) in next.iter().enumerate() {
            pos[id] = k;
        }
        for &a in next.iter().skip(1) {
            if a == x || in_cyc[best[a]] {
                best[a] = next[fold_argmax(next.iter().map(|&b| val(&dep, &head, a, b)))];
            }
        }
        alive = next;
        levels.push(Level {
            cyc,
            held,
            cyc_heads,
            rest,
            x,
        });
    }
    // the last level's greedy heads, then expand each contraction back
    let mut out: Vec<usize> = best.clone();
    while let Some(l) = levels.pop() {
        for &d in l.rest.iter().skip(1) {
            if out[d] == l.x {
                out[d] = l.cyc[fold_argmax(l.cyc.iter().map(|&j| val(&dep, &head, d, j)))];
            }
        }
        for (&i, &hh) in l.cyc.iter().zip(&l.cyc_heads) {
            out[i] = hh;
        }
        let hx = out[l.x];
        let a = fold_argmax(
            l.cyc
                .iter()
                .zip(&l.held)
                .map(|(&i, &hv)| val(&dep, &head, i, hx) - hv),
        );
        out[l.cyc[a]] = hx;
    }
    let mut r: Vec<i64> = out[..n].iter().map(|&h| idx(h)).collect();
    r[0] = -1;
    r
}

/// `_chu_liu_edmonds` in the reference's own shape: a new matrix per
/// contraction. Used when the scores hold a NaN, and as the test oracle.
fn cle_reference(s: &Mat) -> Vec<i64> {
    let n = s.n();
    let mut heads: Vec<i64> = (0..n).map(|i| idx(argmax(s.row(i)))).collect();
    if n == 0 {
        return heads;
    }
    heads[0] = -1;
    let Some(cyc) = cycle(&heads) else {
        return heads;
    };
    let rest: Vec<usize> = (0..n).filter(|i| !cyc.contains(i)).collect();
    let c = rest.len();
    let mut s2 = Mat::full(c + 1, f64::NEG_INFINITY);
    for (a, &i) in rest.iter().enumerate() {
        for (b, &j) in rest.iter().enumerate() {
            s2.set(a, b, s.get(i, j));
        }
    }
    let held: Vec<f64> = cyc
        .iter()
        .map(|&i| s.get(i, usize::try_from(heads[i]).unwrap_or(0)))
        .collect();
    // enter[a][b] = s[cyc[a]][rest[b]] - held[a]
    let enter: Vec<Vec<f64>> = cyc
        .iter()
        .enumerate()
        .map(|(a, &i)| rest.iter().map(|&j| s.get(i, j) - held[a]).collect())
        .collect();
    let mut col = vec![0.0f64; cyc.len()];
    for b in 0..c {
        for (a, r) in enter.iter().enumerate() {
            col[a] = r[b];
        }
        s2.set(c, b, max(&col));
    }
    let leave: Vec<Vec<f64>> = rest
        .iter()
        .map(|&i| cyc.iter().map(|&j| s.get(i, j)).collect())
        .collect();
    for (a, l) in leave.iter().enumerate() {
        s2.set(a, c, max(l));
    }
    s2.fill_diagonal(f64::NEG_INFINITY);
    let sub = cle_reference(&s2);
    let mut out = heads.clone();
    let at = |x: i64| usize::try_from(x).unwrap_or(0);
    for (k, &d) in rest.iter().enumerate() {
        if d == 0 {
            continue;
        }
        out[d] = if at(sub[k]) == c {
            idx(cyc[argmax(&leave[k])])
        } else {
            idx(rest[at(sub[k])])
        };
    }
    let h = at(sub[c]);
    for (a, r) in enter.iter().enumerate() {
        col[a] = r[h];
    }
    out[cyc[argmax(&col)]] = idx(rest[h]);
    out
}

/// `tree_heads`: Chu-Liu-Edmonds, then one root: with several words on the
/// root, the best tree among those keeping exactly one of them there.
///
/// The reference runs Chu-Liu-Edmonds once per root word and keeps the first
/// best score. This computes, for every word `r` at once, the exact best
/// score of a tree with only `r` on the root ([`root_bounds`]), then runs the
/// reference's per-root search best bound first, skipping a root whose bound
/// plus the float slack is below the best score found: its score cannot reach
/// the maximum, so it cannot be the first root to reach it. The roots run are
/// then replayed in index order with the reference's strict comparison, so
/// ties break the same way. Scores that are not all finite take the
/// reference's loop ([`tree_heads_each`]).
pub fn tree_heads(s: &Mat) -> Vec<i64> {
    let heads = chu_liu_edmonds(s);
    let roots: Vec<usize> = (1..heads.len()).filter(|&i| heads[i] == 0).collect();
    if roots.len() <= 1 {
        return heads;
    }
    let Some((bound, slack)) = root_bounds(s) else {
        return tree_heads_each(s, heads, &roots);
    };
    let mut order = roots.clone();
    order.sort_by(|&a, &b| bound[b].total_cmp(&bound[a]).then(a.cmp(&b)));
    let mut top = f64::NEG_INFINITY;
    let mut ran: Vec<(usize, Vec<i64>, f64)> = Vec::new();
    for r in order {
        if bound[r] + slack < top {
            continue;
        }
        let (h, score) = rooted_tree(s, r);
        if score > top {
            top = score;
        }
        ran.push((r, h, score));
    }
    ran.sort_by_key(|x| x.0);
    let (mut best, mut best_score) = (heads, f64::NEG_INFINITY);
    for (_, h, score) in ran {
        if score > best_score {
            best = h;
            best_score = score;
        }
    }
    best
}

/// The reference's root loop: one Chu-Liu-Edmonds per root word.
fn tree_heads_each(s: &Mat, heads: Vec<i64>, roots: &[usize]) -> Vec<i64> {
    let (mut best, mut best_score) = (heads, f64::NEG_INFINITY);
    for &r in roots {
        let (h, score) = rooted_tree(s, r);
        if score > best_score {
            best = h;
            best_score = score;
        }
    }
    best
}

/// One step of the reference's root loop: the tree over `s` with every root
/// arc but `r`'s masked, and its score.
fn rooted_tree(s: &Mat, r: usize) -> (Vec<i64>, f64) {
    let mut t = s.clone();
    for i in 1..t.n() {
        t.set(i, 0, f64::NEG_INFINITY);
    }
    t.set(r, 0, s.get(r, 0));
    let h = chu_liu_edmonds(&t);
    let vals: Vec<f64> = (1..h.len())
        .map(|i| t.get(i, usize::try_from(h[i]).unwrap_or(0)))
        .collect();
    let score = sum(&vals);
    (h, score)
}

/// For every word `r` of `s` (index 1..n), the best score of a tree with
/// only `r` on the root: `s[r][0]` plus the maximum arborescence over the
/// words rooted at `r`; and a slack that bounds the float error of these
/// values and of a tree's summed score. `None` unless every arc of a word
/// (row 1..n, off the diagonal) is finite.
///
/// One Chu-Liu-Edmonds over the words without the root node, contracting
/// until one node is left. Every greedy cycle keeps all but one of its arcs
/// in a best arborescence for any root (Karp, 1971); for a root inside the
/// cycle the arc dropped is the one into the root's node. So with weights
/// reduced as in the contraction, the best arborescence rooted at `r` weighs
/// the sum of every cycle's held arcs less the held arc into `r`'s node in
/// each cycle that contains it.
fn root_bounds(s: &Mat) -> Option<(Vec<f64>, f64)> {
    let n = s.n();
    let mut mag = 0.0f64;
    for i in 1..n {
        let mut m = 0.0f64;
        for j in 0..n {
            if j != i {
                let v = s.get(i, j);
                if !v.is_finite() {
                    return None;
                }
                m = m.max(v.abs());
            }
        }
        mag += m;
    }
    let m = n.saturating_sub(1);
    if m < 2 {
        return None;
    }
    // node ids: word w is w - 1; a contracted node gets the next id and keeps
    // its row (dep: its value taking each head) and column (head: each
    // node's value taking it as head), as in `chu_liu_edmonds`
    let mut dep: Vec<Vec<f64>> = Vec::new();
    let mut head: Vec<Vec<f64>> = Vec::new();
    let val = |dep: &Vec<Vec<f64>>, head: &Vec<Vec<f64>>, a: usize, b: usize| -> f64 {
        if a == b {
            f64::NEG_INFINITY
        } else if a < m && b < m {
            s.get(a + 1, b + 1)
        } else if a > b {
            dep[a - m][b]
        } else {
            head[b - m][a]
        }
    };
    let mut alive: Vec<usize> = (0..m).collect();
    let mut best: Vec<usize> = (0..m)
        .map(|a| {
            let mut bi = usize::from(a == 0);
            for b in 0..m {
                if b != a && s.get(a + 1, b + 1) > s.get(a + 1, bi + 1) {
                    bi = b;
                }
            }
            bi
        })
        .collect();
    let mut parent: Vec<usize> = vec![usize::MAX; m];
    let mut held_in: Vec<f64> = vec![0.0; m];
    let mut total = 0.0f64;
    let mut seen: Vec<usize> = vec![usize::MAX; m];
    while alive.len() > 1 {
        // every alive node has a best head among the others: walk to a cycle
        let mut a = alive[0];
        let step = alive.len();
        while seen[a] != step {
            seen[a] = step;
            a = best[a];
        }
        let mut cyc = vec![a];
        let mut b = best[a];
        while b != a {
            cyc.push(b);
            b = best[b];
        }
        let x = m + dep.len();
        let held: Vec<f64> = cyc.iter().map(|&c| val(&dep, &head, c, best[c])).collect();
        parent.resize(x + 1, usize::MAX);
        held_in.resize(x + 1, 0.0);
        best.resize(x + 1, 0);
        seen.resize(x + 1, usize::MAX);
        let mut in_cyc = vec![false; x];
        for (&c, &hv) in cyc.iter().zip(&held) {
            in_cyc[c] = true;
            parent[c] = x;
            held_in[c] = hv;
            total += hv;
        }
        let rest: Vec<usize> = alive.iter().copied().filter(|&i| !in_cyc[i]).collect();
        let mut d = vec![f64::NEG_INFINITY; x];
        let mut h = vec![f64::NEG_INFINITY; x];
        for &b in &rest {
            d[b] = cyc
                .iter()
                .zip(&held)
                .map(|(&c, &hv)| val(&dep, &head, c, b) - hv)
                .fold(f64::NEG_INFINITY, f64::max);
            h[b] = cyc
                .iter()
                .map(|&c| val(&dep, &head, b, c))
                .fold(f64::NEG_INFINITY, f64::max);
        }
        // a node whose best head was in the cycle takes the new node: its
        // value there is the maximum over the cycle, its old best
        for &a in &rest {
            if in_cyc[best[a]] {
                best[a] = x;
            }
        }
        let mut bx = rest.first().copied().unwrap_or(x);
        for &b in &rest {
            if d[b] > d[bx] {
                bx = b;
            }
        }
        best[x] = bx;
        dep.push(d);
        head.push(h);
        alive = rest;
        alive.push(x);
    }
    // pen[id]: the held arcs into the node's ancestors' children on its path
    let top = alive[0];
    let mut pen = vec![0.0f64; top + 1];
    for id in (0..top).rev() {
        pen[id] = pen[parent[id]] + held_in[id];
    }
    let mut bound = vec![f64::NEG_INFINITY; n];
    for w in 1..n {
        bound[w] = s.get(w, 0) + (total - pen[w - 1]);
    }
    // every value above and a tree's score are sums and differences of at
    // most n arcs per dependent, along at most n levels: the error is below
    // n^2 * 2^-52 * 2 * mag; this is 1e-10 * n * mag, larger up to n = 2e5
    #[allow(clippy::cast_precision_loss)]
    let slack = 1e-10 * n as f64 * (1.0 + mag);
    Some((bound, slack))
}

/// `decode_trees`: one tree per sentence over `arc` (`[W, W + 1]` row-major
/// float32, column 0 the root); returns head columns (0: root, else the
/// head word + 1).
pub fn decode_trees(arc: &[f32], w: usize, sent: &[i64], wm: &[bool]) -> Vec<i64> {
    let cols = w + 1;
    let mut out: Vec<i64> = arc.chunks(cols).map(|r| idx(argmax(r))).collect();
    let lp = log_softmax(arc, cols);
    let mut sids: Vec<i64> = sent
        .iter()
        .zip(wm)
        .filter(|(s, m)| **m && **s >= 0)
        .map(|(s, _)| *s)
        .collect();
    sids.sort_unstable();
    sids.dedup();
    for sid in sids {
        let ws: Vec<usize> = (0..sent.len())
            .filter(|&i| sent[i] == sid && wm[i])
            .collect();
        let n = ws.len();
        let mut s = Mat::full(n + 1, f64::NEG_INFINITY);
        for (a, &wi) in ws.iter().enumerate() {
            s.set(a + 1, 0, f64::from(lp[wi * cols]));
            for (b, &wj) in ws.iter().enumerate() {
                s.set(a + 1, b + 1, f64::from(lp[wi * cols + wj + 1]));
            }
        }
        s.fill_diagonal(f64::NEG_INFINITY);
        let h = tree_heads(&s);
        for (a, &wi) in ws.iter().enumerate() {
            let ha = h[a + 1];
            out[wi] = if ha == 0 {
                0
            } else {
                idx(ws[usize::try_from((ha - 1).max(0)).unwrap_or(0)]) + 1
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct O(T·C²) form `viterbi` replaced, kept as its oracle.
    fn viterbi_direct(
        logp: &[f32],
        c: usize,
        allowed: &[Vec<bool>],
        start: &[bool],
        keep: Option<&[bool]>,
    ) -> Vec<usize> {
        if c == 0 || logp.is_empty() {
            return Vec::new();
        }
        #[allow(clippy::cast_possible_truncation)]
        let negv32 = NEGV as f32;
        let lp: Vec<f32> = match keep {
            Some(k) => logp
                .iter()
                .zip(k)
                .map(|(&v, &ok)| if ok { v } else { negv32 })
                .collect(),
            None => logp.to_vec(),
        };
        let t_len = lp.len() / c;
        let trans: Vec<Vec<f64>> = allowed
            .iter()
            .map(|r| r.iter().map(|&a| if a { 0.0 } else { NEGV }).collect())
            .collect();
        let mut score: Vec<f64> = (0..c)
            .map(|j| f64::from(if start[j] { lp[j] } else { negv32 }))
            .collect();
        let mut back = vec![0usize; t_len * c];
        let mut col = vec![0.0f64; c];
        for t in 1..t_len {
            let mut ns = vec![0.0f64; c];
            for j in 0..c {
                for i in 0..c {
                    col[i] = score[i] + trans[i][j];
                }
                let b = argmax(&col);
                back[t * c + j] = b;
                ns[j] = col[b] + f64::from(lp[t * c + j]);
            }
            score = ns;
        }
        let mut path = vec![0usize; t_len];
        path[t_len - 1] = argmax(&score);
        for t in (1..t_len).rev() {
            path[t - 1] = back[t * c + path[t]];
        }
        path
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(4096))]
        #[test]
        fn cle_equals_the_reference_form(n in 1usize..60, seed in proptest::prelude::any::<u64>(), coarse in proptest::prelude::any::<bool>()) {
            let mut x = seed | 1;
            let mut next = || {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                x >> 33
            };
            let mut s = Mat::full(n + 1, f64::NEG_INFINITY);
            for i in 1..=n {
                for j in 0..=n {
                    // coarse values tie often; fine ones are float32 log-probs
                    #[allow(clippy::cast_precision_loss)]
                    let v = if coarse { (next() % 5) as f64 * -0.5 } else { f64::from(-((next() % 100_000) as f32) / 9_999.0) };
                    s.set(i, j, v);
                }
            }
            s.fill_diagonal(f64::NEG_INFINITY);
            proptest::prop_assert_eq!(chu_liu_edmonds(&s), cle_reference(&s));
        }
    }

    /// A score matrix from a small LCG: coarse values tie often, fine ones
    /// are float32 log-probs; `lift` raises the root column so many words
    /// go to the root; `holes` masks a few arcs.
    fn random_scores(n: usize, seed: u64, coarse: bool, lift: u64, holes: bool) -> Mat {
        let mut x = seed | 1;
        let mut next = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            x >> 33
        };
        let mut s = Mat::full(n + 1, f64::NEG_INFINITY);
        for i in 1..=n {
            for j in 0..=n {
                #[allow(clippy::cast_precision_loss)]
                let mut v = if coarse {
                    (next() % 5) as f64 * -0.5
                } else {
                    f64::from(-((next() % 100_000) as f32) / 9_999.0)
                };
                if j == 0 {
                    #[allow(clippy::cast_precision_loss)]
                    let up = if coarse {
                        (lift % 3) as f64 * 0.5
                    } else {
                        f64::from((lift % 12) as f32 / 1.5)
                    };
                    v += up;
                }
                if holes && next() % 17 == 0 {
                    v = f64::NEG_INFINITY;
                }
                s.set(i, j, v);
            }
        }
        s.fill_diagonal(f64::NEG_INFINITY);
        s
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(2048))]
        #[test]
        fn tree_heads_equals_the_root_loop(
            n in 2usize..48,
            seed in proptest::prelude::any::<u64>(),
            coarse in proptest::prelude::any::<bool>(),
            lift in 0u64..12,
            holes in proptest::prelude::any::<bool>(),
        ) {
            let s = random_scores(n, seed, coarse, lift, holes && seed % 4 == 0);
            let heads = chu_liu_edmonds(&s);
            let roots: Vec<usize> = (1..heads.len()).filter(|&i| heads[i] == 0).collect();
            let want = if roots.len() <= 1 { heads } else { tree_heads_each(&s, heads, &roots) };
            proptest::prop_assert_eq!(tree_heads(&s), want);
        }

        #[test]
        fn root_bounds_are_each_roots_best_score(
            n in 2usize..40,
            seed in proptest::prelude::any::<u64>(),
            coarse in proptest::prelude::any::<bool>(),
            lift in 0u64..12,
        ) {
            let s = random_scores(n, seed, coarse, lift, false);
            let (bound, slack) = root_bounds(&s).unwrap();
            for (r, &b) in bound.iter().enumerate().skip(1) {
                let (_, score) = rooted_tree(&s, r);
                proptest::prop_assert!(score <= b + slack, "r {} score {} bound {}", r, score, b);
                proptest::prop_assert!(score >= b - slack, "r {} score {} bound {}", r, score, b);
            }
        }
    }

    #[test]
    fn many_roots_long_sentence() {
        // every word prefers the root: one root kept, as the root loop keeps it
        for seed in 0..8u64 {
            let s = random_scores(300, seed, seed % 2 == 0, 11, false);
            let heads = chu_liu_edmonds(&s);
            let roots: Vec<usize> = (1..heads.len()).filter(|&i| heads[i] == 0).collect();
            assert!(roots.len() > 50, "{}", roots.len());
            assert_eq!(tree_heads(&s), tree_heads_each(&s, heads, &roots));
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(512))]
        #[test]
        fn viterbi_equals_the_direct_form(
            roles in 1usize..6,
            t_len in 1usize..40,
            seed in proptest::prelude::any::<u64>(),
            mask in 0u8..4,
            masked_rate in 0u32..100,
        ) {
            // tags O, B-r, I-r; logits from a small LCG, coarse values so ties happen
            let mut tags = vec!["O".to_string()];
            for r in 0..roles {
                tags.push(format!("B-R{r}"));
                tags.push(format!("I-R{r}"));
            }
            let c = tags.len();
            let mut x = seed | 1;
            let mut next = || {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                x >> 33
            };
            #[allow(clippy::cast_precision_loss)]
            let logits: Vec<f32> = (0..t_len * c).map(|_| (next() % 17) as f32 * 0.25 - 2.0).collect();
            let lp = log_softmax(&logits, c);
            let (al, st) = bio_constraints(&tags);
            // mask 0: none; 1: random cells; 2: whole rows; 3: everything but one tag
            let keep: Option<Vec<bool>> = match mask {
                0 => None,
                1 => Some((0..t_len * c).map(|_| next() % 100 >= u64::from(masked_rate)).collect()),
                2 => {
                    let rows: Vec<bool> = (0..t_len).map(|_| next() % 100 >= u64::from(masked_rate)).collect();
                    Some((0..t_len * c).map(|k| rows[k / c]).collect())
                }
                _ => Some((0..t_len * c).map(|k| k % c == c - 1).collect()),
            };
            let want = viterbi_direct(&lp, c, &al, &st, keep.as_deref());
            let got = viterbi(&lp, c, &al, &st, keep.as_deref());
            proptest::prop_assert_eq!(got, want);
        }
    }

    #[test]
    fn pairwise_matches_numpy_blocks() {
        // below 8 elements: a plain loop; at 8..=128: eight accumulators
        let a: Vec<f64> = (0..20).map(|i| 0.1 * f64::from(i)).collect();
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        for i in (8..16).step_by(8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
        }
        let mut want = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for x in &a[16..] {
            want += x;
        }
        assert_eq!(pairwise(&a).to_bits(), want.to_bits());
    }

    #[test]
    fn argmax_takes_first_max_and_first_nan() {
        assert_eq!(argmax(&[1.0f32, 3.0, 3.0]), 1);
        assert_eq!(argmax(&[1.0f64, f64::NAN, 9.0, f64::NAN]), 1);
        assert!(max(&[1.0, f64::NAN]).is_nan());
    }

    #[test]
    fn bio() {
        // an I- tag continues the open span whatever its type, as the reference does
        let tags = ["O", "B-PER", "I-PER", "I-ORG", "O", "I-LOC"];
        assert_eq!(
            bio_spans(&tags),
            vec![("PER".to_string(), 1, 4), ("LOC".to_string(), 5, 6)]
        );
        let (al, st) = bio_constraints(&["O", "B-X", "I-X"]);
        assert_eq!(st, [true, true, false]);
        assert!(!al[0][2]);
        assert!(al[1][2] && al[2][2]);
    }

    #[test]
    fn trees_resolve_a_cycle() {
        // words 1 and 2 prefer each other; the root prefers word 1
        let mut s = Mat::full(3, f64::NEG_INFINITY);
        s.set(1, 0, -1.0);
        s.set(1, 2, -0.1);
        s.set(2, 0, -5.0);
        s.set(2, 1, -0.1);
        assert_eq!(tree_heads(&s), [-1, 0, 1]);
    }
}
