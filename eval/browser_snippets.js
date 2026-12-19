// Injected into app.tryelip.ai to read job-detail panels (read-only).
// window.__harvest(K): starting from the open detail panel, read K jobs by
// clicking the panel's "Next job" arrow; resolves to parsed records.
window.__parse = (raw) => {
  let t = raw.replace(/^Your picks\n\/\n[^\n]*\n\d+ of \d+\n/, '');
  const L = t.split('\n').map(s => s.trim()).filter(Boolean);
  let i = L[0].length === 1 ? 1 : 0;
  const company = L[i], location = L[i + 1], fit = L[i + 2];
  let j = i + 3;
  while (/^(Apply|Applied|Saved|Save|Tailored resume ready)$/.test(L[j])) j++;
  const title = L[j];
  const desc = L[j + 1] === 'Pay' ? '' : L[j + 1];
  const g = (re) => ((t.match(re) || [])[1] || '').trim();
  const sec = (h) => {
    const k = L.indexOf(h); if (k < 0) return [];
    const out = [];
    for (let m = k + 1; m < L.length; m++) {
      if (/^(What you'd do|They'll screen for|Good to have|Perks|Skills they want)$/.test(L[m]) || /^At /.test(L[m])) break;
      if (!/on your profile/.test(L[m])) out.push(L[m].replace(/^✓\s*/, ''));
    }
    return out;
  };
  return {
    company, location, elip_fit: fit, title, description: desc,
    pay: g(/\nPay\n([^\n]*)/), work: g(/\nWork\n([^\n]*)/), type: g(/\nType\n([^\n]*)/),
    elip_take: g(/Elip.s take\n+([^\n]*)/),
    duties: sec("What you'd do"),
    screens: sec("They'll screen for").concat(sec('Good to have').map(s => '(nice) ' + s)),
    perks: sec('Perks'), skills: sec('Skills they want'),
  };
};

window.__harvest = async (K) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const pick = (lab) => [...document.querySelectorAll(`button[aria-label="${lab}"]`)]
    .find(b => { const r = b.getBoundingClientRect(); return r.left > 1200 && r.top < 80 && r.top > 0; });
  const getText = () => {
    let e = pick('Next job');
    while (e && !/Elip.s take|\nPay\n/.test(e.innerText || '')) e = e.parentElement;
    return e ? e.innerText : '';
  };
  const idx = () => { const m = getText().match(/(?:^|\n)(\d+) of (\d+)(?:\n|$)/); return m ? +m[1] : 0; };
  const out = [];
  for (let n = 0; n < K; n++) {
    const i = idx(); await sleep(500);
    out.push(window.__parse(getText().replace(/https?:\S+/g, '').replace(/People to message[\s\S]*/, '')));
    if (n === K - 1) break;
    const b = pick('Next job'); if (!b || b.disabled) break;
    b.click();
    for (let w = 0; w < 40 && idx() === i; w++) await sleep(200);
  }
  return out;
};
'ok';
