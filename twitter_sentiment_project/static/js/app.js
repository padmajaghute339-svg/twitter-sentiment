const SAMPLE={n_tweets:200000,class_counts:{negative:100110,positive:99890},best_model:"Logistic Regression",
models:{"Logistic Regression":{accuracy:.795,f1:.797},"Linear SVM":{accuracy:.791,f1:.793},"Naive Bayes":{accuracy:.776,f1:.781}},
confusion:[[15620,4380],[3820,16180]],
report:{negative:{precision:.804,recall:.781,"f1-score":.792,support:20000},positive:{precision:.787,recall:.809,"f1-score":.798,support:20000}},
top_positive:[["thanks",3.1],["love",2.9],["thank",2.7],["awesome",2.5],["happy",2.4],["great",2.2],["welcome",2.1],["glad",2.0],["nice",1.9],["good morning",1.8]],
top_negative:[["sad",-4.0],["sick",-3.6],["miss",-3.3],["hate",-3.1],["sorry",-2.9],["wish",-2.8],["poor",-2.6],["bummer",-2.5],["headache",-2.4],["not good",-2.3]]};
const $=id=>document.getElementById(id),pct=x=>(x*100).toFixed(1)+"%",fmt=n=>n.toLocaleString();

function render(d,sample){
  const b=$("banner");b.hidden=!sample;
  if(sample)b.innerHTML="<b>Sample numbers shown.</b> Run <code>python train.py --data &lt;csv&gt;</code> to replace them with your real results.";
  const bm=d.models[d.best_model],r=d.report;
  $("kpis").innerHTML=[["Tweets analyzed",fmt(d.n_tweets)],["Best model",d.best_model],["Accuracy",pct(bm.accuracy)],["F1 score",pct(bm.f1)]]
    .map(([l,v])=>`<div class="card kpi"><div class="v" style="font-size:${v.length>12?20:28}px">${v}</div><div class="l">${l}</div></div>`).join("");
  const mx=Math.max(...Object.values(d.models).map(m=>m.f1));
  $("models").innerHTML=Object.entries(d.models).map(([n,m])=>`<div class="bar"><span class="n">${n}</span><span class="t"><span class="f" style="width:${m.f1*100}%;background:${m.f1===mx?'var(--acc)':'var(--acc2)'}"></span></span><span class="x">${pct(m.f1)}</span></div>`).join("");
  const p=d.class_counts.positive,n=d.class_counts.negative,t=p+n,R=60,C=2*Math.PI*R;
  $("donut").innerHTML=`<svg width="170" height="170" viewBox="0 0 170 170"><g transform="rotate(-90 85 85)"><circle cx="85" cy="85" r="${R}" fill="none" stroke="var(--neg)" stroke-width="26"/><circle cx="85" cy="85" r="${R}" fill="none" stroke="var(--pos)" stroke-width="26" stroke-dasharray="${C*p/t} ${C}"/></g><text x="85" y="82" text-anchor="middle" font-size="20" font-weight="700" fill="var(--text)">${fmt(t)}</text><text x="85" y="100" text-anchor="middle" font-size="11" fill="var(--mut)">tweets</text></svg>`;
  $("legend").innerHTML=`<span class="chip static" style="color:var(--pos)">Positive ${pct(p/t)}</span><span class="chip static" style="color:var(--neg)">Negative ${pct(n/t)}</span>`;
  const c=d.confusion,cm=Math.max(...c.flat());
  const cell=(v,ok)=>`<div class="c" style="background:color-mix(in srgb,${ok?'var(--pos)':'var(--neg)'} ${(.35+.65*v/cm)*100}%,var(--card))">${fmt(v)}</div>`;
  $("cm").className="cm";
  $("cm").innerHTML=`<span></span><span class="h">Pred. neg</span><span class="h">Pred. pos</span><span class="h">Actual<br>neg</span>${cell(c[0][0],1)}${cell(c[0][1],0)}<span class="h">Actual<br>pos</span>${cell(c[1][0],0)}${cell(c[1][1],1)}`;
  const words=(a,col)=>{const m=Math.max(1e-9,...a.map(x=>Math.abs(x[1])));return a.length?a.map(([w,s])=>`<div class="bar"><span class="n">${w}</span><span class="t"><span class="f" style="width:${Math.abs(s)/m*100}%;background:${col}"></span></span><span class="x">${s.toFixed(2)}</span></div>`).join(""):'<div class="l">Not available for this model.</div>'};
  $("pos").innerHTML=words(d.top_positive,"var(--pos)");$("neg").innerHTML=words(d.top_negative,"var(--neg)");
  $("rep").innerHTML="<tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>"+["negative","positive"].map(k=>`<tr><td>${k}</td><td>${pct(r[k].precision)}</td><td>${pct(r[k].recall)}</td><td>${pct(r[k]["f1-score"])}</td><td>${fmt(r[k].support)}</td></tr>`).join("");
}

fetch("/api/results").then(r=>{if(!r.ok)throw 0;return r.json()}).then(d=>render(d,false)).catch(()=>render(SAMPLE,true));

const EX=["I love this so much, best day ever!","Worst customer service, totally disappointed","Not bad at all, pretty happy with it"];
$("examples").innerHTML=EX.map(e=>`<span class="chip">${e.slice(0,22)}…</span>`).join("");
[...$("examples").children].forEach((el,i)=>el.onclick=()=>{$("text").value=EX[i];analyze()});

async function analyze(){
  const text=$("text").value.trim(),box=$("result");if(!text)return;
  $("go").disabled=true;$("go").textContent="Analyzing…";box.hidden=false;box.className="result";
  try{
    const res=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text})});
    const d=await res.json();if(!res.ok)throw new Error(d.error||"Request failed");
    const pos=d.label==="positive";box.className="result "+d.label;
    box.innerHTML=`<div class="big">${pos?"😊 Positive":"😞 Negative"} · ${pct(d.confidence)}</div><div class="meter"><i style="width:${d.confidence*100}%;background:var(--${pos?'pos':'neg'})"></i></div><small>Cleaned text: ${d.cleaned.replace(/</g,"&lt;")}</small>`;
  }catch(e){box.className="result";box.textContent=e.message}
  $("go").disabled=false;$("go").textContent="Analyze";
}
$("go").onclick=analyze;
$("text").addEventListener("keydown",e=>{if(e.key==="Enter"&&(e.ctrlKey||e.metaKey))analyze()});
