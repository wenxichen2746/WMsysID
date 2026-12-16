// Page behaviour: clips play only while they are on screen, sections fade in once.
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const vio = new IntersectionObserver((es) => {
  for (const e of es) {
    const v = e.target;
    if (e.isIntersecting) { if (!v.src) v.src = v.dataset.src; if (!still) v.play().catch(() => {}); } else if (v.src) v.pause();
  }
}, { threshold: 0.35 });
for (const v of document.querySelectorAll('video[data-src]')) {
  vio.observe(v); if (still) v.controls = true;
  v.addEventListener('click', () => (v.paused ? v.play() : v.pause()));
}
const rio = new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) { e.target.classList.add('in'); rio.unobserve(e.target); } }, { threshold: 0.12 });
for (const el of document.querySelectorAll('.reveal')) rio.observe(el);
