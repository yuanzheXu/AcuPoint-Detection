"""在真实手机视口下渲染页面，找出被裁掉/挤出去的元素。

用法: python tools/mobile_check.py [路径] [宽] [高]
默认: / 390 844
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from e2e_browser import BASE, launch, shutdown  # noqa: E402

OUT = Path(r"D:\acupoint_web\shots\mobile")

PROBE = """JSON.stringify({
  viewport: document.documentElement.clientWidth + 'x' + document.documentElement.clientHeight,
  scrollW: document.documentElement.scrollWidth,
  bodyW: document.body.scrollWidth,
  clipped: Array.from(document.querySelectorAll('body *')).filter(function(el){
      var r = el.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) return false;
      if (el.closest('.main-nav') || el.closest('.nav-toggle')) return false;
      return r.right > document.documentElement.clientWidth + 1 || r.left < -1;
    }).slice(0, 14).map(function(el){
      var r = el.getBoundingClientRect();
      return (el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (el.className && typeof el.className === 'string' ? '.' + el.className.trim().split(/\\s+/).slice(0,2).join('.') : ''))
             + ' right=' + Math.round(r.right) + ' w=' + Math.round(r.width);
    }),
  header: (function(){
    var h = document.getElementById('siteHeader');
    var r = h.getBoundingClientRect();
    var nav = document.getElementById('mainNav');
    var nr = nav.getBoundingClientRect();
    var cs = getComputedStyle(nav);
    return {headerH: Math.round(r.height), navDisplay: cs.display, navTransform: cs.transform,
            navRight: Math.round(nr.right), navW: Math.round(nr.width),
            toggleShown: getComputedStyle(document.getElementById('navToggle')).display,
            links: Array.from(nav.querySelectorAll('a')).map(function(a){
              var b = a.getBoundingClientRect();
              return a.textContent.trim() + '@' + Math.round(b.left) + '-' + Math.round(b.right); })};
  })(),
  heroActions: Array.from(document.querySelectorAll('.hero-actions a')).map(function(a){
    var r = a.getBoundingClientRect();
    return a.textContent.trim() + ' l=' + Math.round(r.left) + ' r=' + Math.round(r.right) + ' w=' + Math.round(r.width); })
})"""


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "/"
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 390
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 844
    OUT.mkdir(parents=True, exist_ok=True)
    proc, cdp = launch(BASE + path, size="1200,900")
    try:
        cdp.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=2, mobile=True)
        cdp.call("Page.reload")
        time.sleep(4)
        print(json.dumps(json.loads(cdp.eval(PROBE)), ensure_ascii=False, indent=1))
        tag = path.strip("/").replace("/", "_").replace("#", "") or "home"
        cdp.shot(OUT / f"{tag}_{w}x{h}.png")
    finally:
        shutdown(proc, cdp)


if __name__ == "__main__":
    main()
