"""在浏览器里注入「修复后的 CSS」验证移动端菜单收起时不再漏出，并对比前后。

不修改任何项目文件：样式通过 CDP 注入到当前页面。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from e2e_browser import BASE, launch, shutdown  # noqa: E402

OUT = Path(r"D:\acupoint_web\shots\mobile")
FIX = """
@media (max-width:860px){
  .main-nav{transform:translateY(calc(-100% - var(--header-h) - 2px)) !important;visibility:hidden;pointer-events:none}
  .main-nav.open{transform:none !important;visibility:visible;pointer-events:auto}
}
"""

PROBE = """JSON.stringify((function(){
  var nav=document.getElementById('mainNav');
  var nr=nav.getBoundingClientRect();
  var cs=getComputedStyle(nav);
  var hit=[0,10,20,30,40,50].map(function(y){
    var e=document.elementFromPoint(195,y);
    return y+':'+(e?(e.tagName.toLowerCase()+(e.id?'#'+e.id:'')+'|'+(e.textContent||'').trim().slice(0,6)):'null');
  });
  return {navTop:Math.round(nr.top),navBottom:Math.round(nr.bottom),navVis:cs.visibility,
          pointer:cs.pointerEvents,hit:hit};
})())"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    proc, cdp = launch(BASE + "/", size="1200,900")
    try:
        cdp.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=2, mobile=True)
        cdp.call("Page.reload")
        time.sleep(4)
        cdp.eval("window.scrollTo(0,0)")
        time.sleep(0.5)
        print("修复前:", json.dumps(json.loads(cdp.eval(PROBE)), ensure_ascii=False))
        cdp.shot(OUT / "nav_before.png")

        cdp.eval("(function(){var s=document.createElement('style');s.id='navfix';s.textContent=%s;document.head.appendChild(s);})()"
                 % json.dumps(FIX))
        time.sleep(0.6)
        print("修复后:", json.dumps(json.loads(cdp.eval(PROBE)), ensure_ascii=False))
        cdp.shot(OUT / "nav_after.png")

        # 展开菜单，确认动画与层级仍然正常
        cdp.eval("document.getElementById('navToggle').click()")
        time.sleep(0.8)
        opened = json.loads(cdp.eval(PROBE))
        print("展开后:", json.dumps(opened, ensure_ascii=False))
        cdp.shot(OUT / "nav_open.png")
    finally:
        shutdown(proc, cdp)


if __name__ == "__main__":
    main()
