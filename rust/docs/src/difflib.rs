//! `difflib.SequenceMatcher(None, a, b).ratio()` over code points, ported line by line from CPython 3.12
//! (including autojunk's "popular element" purge for len(b) >= 200), so close-match scores are identical.

use std::collections::HashMap;

pub fn ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let sm = Matcher::new(&a, &b);
    let matches: usize = sm.matching_blocks().iter().map(|m| m.2).sum();
    let length = a.len() + b.len();
    if length > 0 {
        2.0 * matches as f64 / length as f64
    } else {
        1.0
    }
}

struct Matcher<'a> {
    a: &'a [char],
    b: &'a [char],
    b2j: HashMap<char, Vec<usize>>,
}

impl<'a> Matcher<'a> {
    fn new(a: &'a [char], b: &'a [char]) -> Self {
        let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
        for (i, &e) in b.iter().enumerate() {
            b2j.entry(e).or_default().push(i);
        }
        // no isjunk; autojunk=True purges popular elements
        let n = b.len();
        if n >= 200 {
            let ntest = n / 100 + 1;
            let popular: Vec<char> = b2j.iter().filter(|(_, v)| v.len() > ntest).map(|(k, _)| *k).collect();
            for e in popular {
                b2j.remove(&e);
            }
        }
        Matcher { a, b, b2j }
    }

    fn find_longest_match(&self, alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
        let (a, b) = (self.a, self.b);
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for i in alo..ahi {
            let mut newj2len: HashMap<usize, usize> = HashMap::new();
            if let Some(js) = self.b2j.get(&a[i]) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = if j > 0 { j2len.get(&(j - 1)).copied().unwrap_or(0) } else { 0 } + 1;
                    newj2len.insert(j, k);
                    if k > bestsize {
                        besti = i + 1 - k;
                        bestj = j + 1 - k;
                        bestsize = k;
                    }
                }
            }
            j2len = newj2len;
        }
        // bjunk is empty, so only the "non-junk" extension loops can do anything
        while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    }

    fn matching_blocks(&self) -> Vec<(usize, usize, usize)> {
        let (la, lb) = (self.a.len(), self.b.len());
        let mut queue = vec![(0, la, 0, lb)];
        let mut blocks = Vec::new();
        while let Some((alo, ahi, blo, bhi)) = queue.pop() {
            let (i, j, k) = self.find_longest_match(alo, ahi, blo, bhi);
            if k > 0 {
                blocks.push((i, j, k));
                if alo < i && blo < j {
                    queue.push((alo, i, blo, j));
                }
                if i + k < ahi && j + k < bhi {
                    queue.push((i + k, ahi, j + k, bhi));
                }
            }
        }
        blocks.sort();
        blocks
    }
}

#[cfg(test)]
mod tests {
    use super::ratio;

    #[test]
    fn ratios_match_cpython() {
        // values printed by CPython 3.12 difflib.SequenceMatcher(None, a, b).ratio()
        assert_eq!(ratio("footsizem", "footnotesize"), 0.7619047619047619);
        assert_eq!(ratio("footsizem", "fontsize"), 0.8235294117647058);
        assert_eq!(ratio("hyperef", "hyperref"), 0.9333333333333333);
        assert_eq!(ratio("abc", ""), 0.0);
        assert_eq!(ratio("", ""), 1.0);
        assert_eq!(ratio("qabxcd", "abycdf"), 0.6666666666666666);
    }
}
