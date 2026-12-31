async function(origin, query, wait = null) {
    // Isolated main frame. No field values, HTML or subframe data.
    const valid=()=>location.origin===origin && window===top;
    if(!valid()) return null;
    const words=query.toLowerCase().split(/\s+/).filter(w=>w.length>1).slice(0,8);
    const exact=wait?.mode==='label'?query.toLowerCase():null;
    function scan(){
        const rows = [], doc = document.documentElement;
        if (!doc) return [];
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
            const role=(e.getAttribute("role")||e.tagName).toLowerCase();
            if(!/^(button|a|link|heading|h[1-4]|p|li)$/.test(role)) continue;
            const control=/^(button|a|link)$/.test(role);
            const screens=Math.trunc((r.top+r.height/2)/innerHeight);
            const where=r.bottom<=0?"above":r.top>=innerHeight?"below":"visible";
            const score=(exact && label.toLowerCase()===exact && where==='visible'?100:0)+words.reduce((n,w)=>n+Number(label.toLowerCase().includes(w))*10,0)+(control?4:role.startsWith('h')?2:0)+(where==='visible'?1:0);
            rows.push({role,label,where,screens,score});
        }
        return rows.sort((a,b)=>b.score-a.score).slice(0,32);
    }
    if(!wait) return scan();
    const enough = rows => {
        if(exact) return rows.some(r=>r.where==='visible' && r.label.toLowerCase()===exact);
        if(wait.mode==='change') {
            // A cue to re-read. It is never proof of a completed action.
            return rows.slice(0,18).some(r=>r.where==='visible' &&
                !wait.previous.some(p=>p[0]===r.role && p[1]===r.label && p[2]===r.where));
        }
        return rows.length>0;
    };
    const first=scan();
    if(enough(first)) return first;
    return new Promise(resolve=>{
        let pending=0, closed=false;
        function finish(rows){
            closed=true;
            observer.disconnect();
            clearTimeout(pending);
            clearTimeout(deadline);
            removeEventListener("scroll",schedule,true);
            removeEventListener("transitionend",schedule,true);
            resolve(valid()?rows:null);
        }
        function check(){
            pending=0;
            if(closed) return;
            if(!valid()) return finish(null);
            const rows=scan();
            if(enough(rows)) finish(rows);
        }
        function schedule(){
            if(!pending && !closed) pending=setTimeout(check,8);
        }
        const observer=new MutationObserver(schedule);
        const deadline=setTimeout(()=>finish(valid()?scan():null), Math.min(wait.ms,2000));
        observer.observe(document,{subtree:true,childList:true,characterData:true,attributes:true,
            attributeFilter:["hidden","aria-hidden","aria-label","class","style","role","open","inert"]});
        addEventListener("scroll",schedule,true);
        addEventListener("transitionend",schedule,true);
    });
}
