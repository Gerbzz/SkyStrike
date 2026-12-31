async function(origin, query) {
    // Main document only. Never expose field values, cookies, hidden DOM or raw HTML.
    if (location.origin !== origin || window !== top) return null;
    const words = query.toLowerCase().split(/\s+/).filter(w => w.length > 1).slice(0,8);
    const rows = [], doc = document.documentElement;
    if (!doc) return null;
    const nodes = doc.querySelectorAll("button,a[href],[role=button],[role=link],h1,h2,h3,h4,[role=heading],p,li");
    for(let i=0; i<Math.min(nodes.length,2400); i++) {
        const e=nodes[i];
        if (e.closest('form,[hidden],[inert],[aria-hidden=true],[contenteditable],[role=textbox],[role=dialog],textarea,select') ||
            e.querySelector('input,textarea,select,[contenteditable]') ||
            !e.checkVisibility({opacityProperty:true,visibilityProperty:true})) continue;
        const r=e.getBoundingClientRect();
        if (r.width<3 || r.height<3 || r.right<=0 || r.left>=innerWidth) continue;
        const label=(e.innerText||e.getAttribute("aria-label")||"").slice(0,240).replace(/\s+/g," ").trim();
        if (!label) continue;
        const role=e.getAttribute("role")||e.tagName.toLowerCase();
        const control=/^(button|a|link)$/.test(role);
        const screens=Math.trunc((r.top+r.height/2)/innerHeight);
        const where=r.bottom<=0?"above":r.top>=innerHeight?"below":"visible";
        const score=words.reduce((n,w)=>n+Number(label.toLowerCase().includes(w))*10,0)+(control?4:role.startsWith('h')?2:0)+(where==='visible'?1:0);
        rows.push({role,label,where,screens,score});
    }
    return location.origin===origin ? rows.sort((a,b)=>b.score-a.score).slice(0,32) : null;
}