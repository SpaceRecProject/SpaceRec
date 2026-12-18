(() => {
  'use strict';
  const DATA_VERSION = '20261217-all36-1';
  const $ = id => document.getElementById(id);
  const state = { slides: [], slide: null, mode: 'compare', position: 33, opacity: 1,
    pair:'he-types', singleImage:'he', spotLayer:null, spotPromise:null,
    cx: 0, cy: 0, zoom: 1, cache: new Map(), failed: new Set(), scheduled: false };
  const canvases = [$('comparisonCanvas'), $('heCanvas'), $('typeCanvas')];
  const comparisonSurfaces = new WeakMap();
  const spotRequests = new Map();
  const images = {he:'H&E',types:'Cell types',spots:'Spot deconv'};
  const pairs = {'he-types':['he','types'],'he-spots':['he','spots'],'types-spots':['types','spots']};
  const activeImages = () => state.mode==='single' ? [state.singleImage] : pairs[state.pair];
  const number = n => n.toLocaleString();
  const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
  const visible = () => state.mode === 'side' ? canvases.slice(1) : [canvases[0]];
  function warn(message) { $('imageWarning').textContent = message; $('imageWarning').hidden = !message; }
  function schedule() {
    if (state.scheduled) return;
    state.scheduled = true;
    requestAnimationFrame(() => { state.scheduled = false; visible().forEach(draw); });
  }
  function fitScale(canvas) { return Math.min(canvas.clientWidth / state.slide.width, canvas.clientHeight / state.slide.height); }
  function view(canvas) {
    const scale = fitScale(canvas) * state.zoom;
    return { scale, x: canvas.clientWidth / 2 - state.cx * scale, y: canvas.clientHeight / 2 - state.cy * scale };
  }
  function tile(url) {
    let entry = state.cache.get(url);
    if (entry) { state.cache.delete(url); state.cache.set(url, entry); return entry; }
    const img = new Image();
    entry = { img, ready: false, promise: null };
    entry.promise = new Promise(resolve => {
      img.onload = () => { entry.ready = true; schedule(); resolve(true); };
      img.onerror = () => { state.failed.add(url); warn('An image tile could not load. Check your connection and reload.'); resolve(false); };
    });
    img.src = url;
    state.cache.set(url, entry);
    // Retain a small working set; each full tile is up to 4 MB decoded.
    if (state.cache.size > 160) {
      for (const [key, candidate] of state.cache) {
        if (candidate.ready && key !== url) { state.cache.delete(key); break; }
      }
    }
    return entry;
  }
  function layer(ctx, canvas, kind, v, level, opacity = 1) {
    const s = state.slide, info = s.levels[level], size = s.tileSize;
    const sx = s.width / info.width * v.scale, sy = s.height / info.height * v.scale;
    const firstX = clamp(Math.floor(-v.x/(size*sx)), 0, info.columns-1);
    const lastX = clamp(Math.floor((canvas.clientWidth-v.x)/(size*sx)), 0, info.columns-1);
    const firstY = clamp(Math.floor(-v.y/(size*sy)), 0, info.rows-1);
    const lastY = clamp(Math.floor((canvas.clientHeight-v.y)/(size*sy)), 0, info.rows-1);
    ctx.globalAlpha = opacity;
    for (let y = firstY; y <= lastY; y++) for (let x = firstX; x <= lastX; x++) {
      const entry = tile(`assets/${s.id}/${kind}/${level}/${x}_${y}.${kind === 'he' ? 'jpg' : 'png'}`);
      if (entry.ready) ctx.drawImage(entry.img, v.x+x*size*sx, v.y+y*size*sy, entry.img.naturalWidth*sx, entry.img.naturalHeight*sy);
    }
    ctx.globalAlpha = 1;
  }
  function spotPaths(data) {
    const paths=data.cellTypes.map(()=>new Path2D()), circles=new Path2D();
    for(const [,x,y,values] of data.spots) {
      const total=values.reduce((a,b)=>a+b,0);
      let angle=-Math.PI/2;
      values.forEach((value,index)=>{
        const end=angle+2*Math.PI*value/total;
        if(value>0) {
          paths[index].moveTo(x,y);
          paths[index].arc(x,y,data.radius,angle,end);
          paths[index].closePath();
        }
        angle=end;
      });
      circles.moveTo(x+data.radius,y);circles.arc(x,y,data.radius,0,2*Math.PI);circles.closePath();
    }
    return {data,paths,circles};
  }
  function loadSpots(slide) {
    if(!spotRequests.has(slide.id)) {
      spotRequests.set(slide.id,fetch(`assets/${slide.id}/spots.json?v=${DATA_VERSION}`).then(r=>{
        if(!r.ok)throw new Error('Could not load spot deconvolution data.');return r.json();
      }).catch(error=>{spotRequests.delete(slide.id);throw error;}));
    }
    return spotRequests.get(slide.id).then(data=>{
      if(state.slide.id!==slide.id)return;
      state.spotLayer=spotPaths(data);
      $('spotStatus').textContent=`RCTD · ${number(data.spots.length)} spots`;
      schedule();
    }).catch(error=>{
      if(state.slide.id===slide.id) {
        $('spotStatus').textContent='Spot data unavailable';
        if(activeImages().includes('spots'))warn(error.message);
      }
    });
  }
  function drawSpots(ctx,canvas,v) {
    if(!state.spotLayer)return;
    const {data,paths,circles}=state.spotLayer;
    ctx.save();ctx.translate(v.x,v.y);ctx.scale(v.scale,v.scale);
    ctx.beginPath();ctx.rect(0,0,state.slide.width,state.slide.height);ctx.clip();
    ctx.globalAlpha=1;
    paths.forEach((path,i)=>{ctx.fillStyle=data.colors[i];ctx.fill(path);});
    ctx.strokeStyle='#303840';ctx.lineWidth=.65/v.scale;ctx.stroke(circles);
    ctx.restore();
    canvas.dataset.spotCount=String(data.spots.length);
  }
  function drawImage(ctx,canvas,kind,v,level) {
    ctx.globalAlpha=1;ctx.fillStyle='#fff';
    ctx.fillRect(0,0,canvas.clientWidth,canvas.clientHeight);
    if(kind==='he') {
      for(const l of [...new Set([0,Math.max(0,level-1),level])])layer(ctx,canvas,'he',v,l);
    } else if(kind==='types') {
      ctx.save();ctx.imageSmoothingEnabled=false;
      layer(ctx,canvas,'types',v,level);ctx.restore();
    } else {
      drawSpots(ctx,canvas,v);
    }
  }
  function draw(canvas) {
    if (!state.slide || !canvas.clientWidth || !canvas.clientHeight) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth*dpr), height = Math.round(canvas.clientHeight*dpr);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    const v = view(canvas), s = state.slide;
    let level = s.levels.findIndex(info => info.width >= s.width*v.scale*dpr);
    if (level < 0) level = s.levels.length-1;
    canvas.dataset.spotCount='0';
    const selected=activeImages();
    if(state.mode==='side') {
      const kind=selected[canvas.id==='heCanvas'?0:1];
      drawImage(ctx,canvas,kind,v,level);canvas.dataset.imageKind=kind;
    } else if(state.mode==='single') {
      drawImage(ctx,canvas,state.singleImage,v,level);canvas.dataset.imageKind=state.singleImage;
    } else {
      drawImage(ctx,canvas,selected[0],v,level);
      if(state.opacity>0) {
        let surface=comparisonSurfaces.get(canvas);
        if(!surface){surface=document.createElement('canvas');comparisonSurfaces.set(canvas,surface);}
        if(surface.width!==width||surface.height!==height){surface.width=width;surface.height=height;}
        const imageCtx=surface.getContext('2d');imageCtx.setTransform(dpr,0,0,dpr,0,0);
        // Render the right image independently on white before optional comparison blending.
        drawImage(imageCtx,canvas,selected[1],v,level);
        ctx.save();
        const edge = canvas.clientWidth*state.position/100;
        ctx.beginPath(); ctx.rect(edge, 0, canvas.clientWidth-edge, canvas.clientHeight); ctx.clip();
        ctx.globalAlpha=state.opacity;
        ctx.drawImage(surface,0,0,width,height,0,0,canvas.clientWidth,canvas.clientHeight);
        ctx.restore();
      }
      canvas.dataset.imageKind=selected.join('-');
    }
    canvas.dataset.level = String(level);
  }
  function reset() {
    if (!state.slide) return;
    state.cx = state.slide.width/2; state.cy = state.slide.height/2; state.zoom = 1;
    $('zoomOutput').value = '1×'; schedule();
  }
  function zoom(factor, canvas = visible()[0], point = null) {
    if (!state.slide) return;
    const before = view(canvas), old = state.zoom;
    state.zoom = clamp(state.zoom*factor, 1, 80);
    if (point && old !== state.zoom) {
      const px = (point.x-before.x)/before.scale, py = (point.y-before.y)/before.scale;
      const after = view(canvas);
      state.cx += px-(point.x-after.x)/after.scale;
      state.cy += py-(point.y-after.y)/after.scale;
    }
    $('zoomOutput').value = `${Number(state.zoom.toFixed(1))}×`; schedule();
  }
  function position(value) {
    state.position = clamp(Number(value), 0, 100);
    $('positionRange').value = String(state.position);
    $('positionOutput').value = `${Math.round(state.position)}%`;
    $('divider').style.left = `${state.position}%`;
    $('divider').setAttribute('aria-valuenow', String(Math.round(state.position))); schedule();
  }
  function select(id) {
    const slide = state.slides.find(s => s.id === id) || state.slides[0];
    state.slide = slide; state.cache.clear(); state.failed.clear(); warn('');
    state.spotLayer=null;$('spotStatus').textContent='Loading RCTD spots…';
    state.spotPromise=loadSpots(slide);
    $('slideSelect').value = slide.id;
    const index = state.slides.indexOf(slide);
    $('sectionCount').textContent = `${index+1} / ${state.slides.length}`;
    $('imageStatus').textContent = `${slide.id} · H&E ${slide.width} × ${slide.height} · ${number(slide.nCells)} nuclei · ${number(slide.nPredicted)} typed`;
    document.title = `${slide.id} · SpaceRec H&E / cell types / spot deconv`;
    const url = new URL(location.href); url.searchParams.set('slide', slide.id); history.replaceState(null, '', url);
    const group = document.createElement('div'); group.className = 'legend-group';
    const heading = document.createElement('h2'); heading.textContent = 'Cell type';
    const list = document.createElement('div'); list.className = 'legend-list';
    Object.entries(slide.colors).forEach(([label,color]) => {
      const item = document.createElement('span'); item.className = 'legend-item';
      const swatch = document.createElement('i'); swatch.style.background = color;
      item.append(swatch, document.createTextNode(`${label} (${number(slide.counts[label] || 0)})`)); list.append(item);
    });
    group.append(heading,list); $('legendBand').replaceChildren(group); reset();
  }
  function updateImageControls() {
    const selected=activeImages();
    $('pairGroup').hidden=state.mode==='single';$('singleImageGroup').hidden=state.mode!=='single';
    $('spotStatus').hidden=!selected.includes('spots');
    $('positionGroup').hidden=state.mode!=='compare';$('opacityGroup').hidden=state.mode!=='compare';
    $('divider').hidden=state.mode!=='compare';
    $('heCaption').textContent=images[pairs[state.pair][0]];
    $('predictionCaption').textContent=images[pairs[state.pair][1]];
    $('imagePairStatus').textContent=selected.map(kind=>images[kind]).join(' / ');
    $('opacityLabel').textContent=`${images[pairs[state.pair][1]]} opacity`;
    document.querySelectorAll('[data-pair]').forEach(b=>{
      const active=b.dataset.pair===state.pair;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));
    });
    document.querySelectorAll('[data-image]').forEach(b=>{
      const active=b.dataset.image===state.singleImage;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));
    });
    schedule();
  }
  function setMode(mode) {
    state.mode = mode;
    $('comparisonView').hidden = mode === 'side'; $('sideView').hidden = mode !== 'side';
    updateImageControls();
    document.querySelectorAll('[data-mode]').forEach(b => {
      const active = b.dataset.mode === mode; b.classList.toggle('active',active); b.setAttribute('aria-pressed',String(active));
    }); schedule();
  }
  canvases.forEach(canvas => {
    let drag = null;
    canvas.addEventListener('pointerdown', e => { if (!state.slide) return; drag = { x:e.clientX,y:e.clientY }; canvas.setPointerCapture(e.pointerId); canvas.classList.add('dragging'); });
    canvas.addEventListener('pointermove', e => {
      if (!drag || !state.slide) return;
      const {scale} = view(canvas); state.cx -= (e.clientX-drag.x)/scale; state.cy -= (e.clientY-drag.y)/scale;
      drag = {x:e.clientX,y:e.clientY}; schedule();
    });
    const end = () => {drag=null;canvas.classList.remove('dragging');};
    canvas.addEventListener('pointerup',end); canvas.addEventListener('pointercancel',end);
    canvas.addEventListener('wheel', e => {e.preventDefault();const r=canvas.getBoundingClientRect();zoom(Math.exp(-e.deltaY*.0015),canvas,{x:e.clientX-r.left,y:e.clientY-r.top});},{passive:false});
    canvas.addEventListener('dblclick', e => {const r=canvas.getBoundingClientRect();zoom(2,canvas,{x:e.clientX-r.left,y:e.clientY-r.top});});
    canvas.addEventListener('keydown', e => {
      if (!state.slide) return;
      const shifts = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
      if(shifts[e.key]) {e.preventDefault();const step=60/view(canvas).scale;state.cx+=shifts[e.key][0]*step;state.cy+=shifts[e.key][1]*step;schedule();}
      if(e.key==='+' || e.key==='=') zoom(1.5,canvas);
      if(e.key==='-') zoom(1/1.5,canvas);
      if(e.key==='0') reset();
    });
  });
  let swiping = false;
  const swipe = e => {const r=$('comparisonView').getBoundingClientRect();position((e.clientX-r.left)/r.width*100);};
  $('divider').addEventListener('pointerdown',e=>{swiping=true;$('divider').setPointerCapture(e.pointerId);swipe(e);});
  $('divider').addEventListener('pointermove',e=>{if(swiping)swipe(e);});
  $('divider').addEventListener('pointerup',()=>{swiping=false;});
  $('divider').addEventListener('pointercancel',()=>{swiping=false;});
  $('divider').addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();position(e.key==='Home'?0:e.key==='End'?100:state.position+(e.key==='ArrowRight'?1:-1));}});
  $('positionRange').addEventListener('input',e=>position(e.target.value));
  $('opacityRange').addEventListener('input',e=>{state.opacity=Number(e.target.value)/100;$('opacityOutput').value=`${e.target.value}%`;schedule();});
  document.querySelectorAll('[data-pair]').forEach(b=>b.addEventListener('click',()=>{state.pair=b.dataset.pair;updateImageControls();}));
  document.querySelectorAll('[data-image]').forEach(b=>b.addEventListener('click',()=>{state.singleImage=b.dataset.image;updateImageControls();}));
  $('slideSelect').addEventListener('change',e=>select(e.target.value));
  function adjacent(delta) {if(!state.slide)return;const i=state.slides.indexOf(state.slide);select(state.slides[(i+delta+state.slides.length)%state.slides.length].id);}
  $('previousSlide').addEventListener('click',()=>adjacent(-1)); $('nextSlide').addEventListener('click',()=>adjacent(1));
  document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
  $('zoomIn').addEventListener('click',()=>zoom(1.6)); $('zoomOut').addEventListener('click',()=>zoom(1/1.6));
  $('resetButton').addEventListener('click',()=>{
    position(33);state.opacity=1;
    $('opacityRange').value='100';$('opacityOutput').value='100%';
    updateImageControls();reset();
  });
  $('exportButton').addEventListener('click',async()=>{
    const button=$('exportButton'); button.disabled=true; button.textContent='Preparing…';
    try {
      const id=state.slide.id, mode=state.mode;
      const selected=activeImages().join('-');
      visible().forEach(draw);
      const pending=[...state.cache.values()].filter(e=>!e.ready).map(e=>e.promise);
      if(activeImages().includes('spots'))pending.push(state.spotPromise);
      await Promise.race([Promise.all(pending),new Promise((_,reject)=>setTimeout(()=>reject(new Error('Images are still loading. Please retry the export.')),20000))]);
      if(state.failed.size)throw new Error('Some tiles failed to load. Reload before exporting.');
      if(id!==state.slide.id || mode!==state.mode || selected!==activeImages().join('-'))throw new Error('The view changed. Please retry the export.');
      if(activeImages().includes('spots')&&!state.spotLayer)throw new Error('Spot data is not ready. Please reload before exporting.');
      visible().forEach(draw);
      const output=document.createElement('canvas'), context=output.getContext('2d');
      const sources=visible(); output.width=sources.reduce((n,c)=>n+c.width,0);output.height=Math.max(...sources.map(c=>c.height));
      context.fillStyle='white';context.fillRect(0,0,output.width,output.height);
      let x=0; for(const canvas of sources){context.drawImage(canvas,x,0);x+=canvas.width;}
      const blob=await new Promise(resolve=>output.toBlob(resolve,'image/png'));
      if(!blob)throw new Error('PNG export failed.');
      const url=URL.createObjectURL(blob), a=document.createElement('a');a.href=url;a.download=`${id}_${selected}_${mode}.png`;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
    }catch(error){warn(error.message);}finally{button.disabled=false;button.textContent='Export PNG';}
  });
  new ResizeObserver(schedule).observe($('stage'));
  window.addEventListener('resize',schedule);
  fetch(`manifest.json?v=${DATA_VERSION}`).then(response=>{if(!response.ok)throw new Error('Could not load the section list.');return response.json();}).then(manifest=>{
    state.slides=manifest.slides.sort((a,b)=>a.id.localeCompare(b.id,undefined,{numeric:true}));
    if(!state.slides.length)throw new Error('No completed sections available.');
    const options=state.slides.map(s=>{const o=document.createElement('option');o.value=s.id;o.textContent=s.id;return o;});
    $('slideSelect').replaceChildren(...options);$('slideSelect').disabled=false;$('exportButton').disabled=false;
    select(new URLSearchParams(location.search).get('slide'));updateImageControls();position(state.position);
  }).catch(error=>{warn(error.message);$('imageStatus').textContent='Unable to load sections.';});
})();
