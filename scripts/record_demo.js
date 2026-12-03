// Record the actual public app. Pauses below are for viewers, not test synchronization.
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const cp = require('node:child_process');
const target = process.env.TARGET_URL || 'https://causaltwin-decide-or-probe.streamlit.app/';
const root = process.env.PROJECT_ROOT || process.cwd();
const out = path.join(root,'deck/demo');
fs.mkdirSync(path.join(out,'raw'),{recursive:true});

(async()=>{
 const browser=await chromium.launch({headless:false});
 const context=await browser.newContext({viewport:{width:1440,height:900},recordVideo:{dir:path.join(out,'raw'),size:{width:1280,height:800}}});
 const zero=Date.now();
 const page=await context.newPage();
 const video=page.video();
 const scenes=[];
 let start=0;
 const scene=async(text)=>{
  const now=(Date.now()-zero)/1000;
  if(scenes.length) scenes[scenes.length-1].end=now;
  scenes.push({start:now,text});
  await page.evaluate(text=>{
   let banner=document.getElementById('recording-caption');
   if(!banner){banner=document.createElement('div');banner.id='recording-caption';document.body.appendChild(banner);}
   Object.assign(banner.style,{position:'fixed',top:'8px',left:'24px',maxWidth:'85%',padding:'10px 16px',
     background:'#1f3864',color:'#fff',font:'600 19px Arial',borderRadius:'5px',zIndex:'2147483647',pointerEvents:'none'});
   banner.textContent=text;
  },text);
 };
 try{
  await page.goto(target,{waitUntil:'domcontentloaded',timeout:60000});
  const app=target.includes('streamlit.app')?page.frameLocator('iframe').first():page;
  await app.getByRole('heading',{name:'CausalTwin: Robust Decisions',exact:true}).waitFor({timeout:60000});
  start=(Date.now()-zero)/1000;
  await scene('CausalTwin: decisions under uncertainty — simulated replay, then live CSV analysis');
  await page.waitForTimeout(5000);
  await app.getByRole('heading',{name:'2 · Try a setpoint change',exact:true}).scrollIntoViewIfNeeded();
  await scene('Try a cooling change: predictions update across rival explanations');
  await app.getByRole('slider').first().focus();
  await app.getByRole('slider').first().press('End');
  await page.waitForTimeout(5000);
  await app.getByRole('heading',{name:"3 · Review the engine's recommendation",exact:true}).scrollIntoViewIfNeeded();
  await scene('Numerical checks are not a safety guarantee. Calibration limitations remain visible.');
  await page.waitForTimeout(6000);
  await app.locator('[class*="st-key-reveal_400_"]').getByText('Reveal hidden-plant outcome',{exact:true}).click();
  await app.getByText('Your trial:',{exact:false}).waitFor();
  await scene('Reveal the simulated outcome only after reviewing the prediction');
  await page.waitForTimeout(5000);
  await app.getByRole('combobox',{name:'Choose an example',exact:true}).click();
  await app.getByRole('option',{name:'Failed recommendation',exact:true}).click();
  await app.getByText(/Seed 414\./).waitFor();
  await app.getByRole('heading',{name:"3 · Review the engine's recommendation",exact:true}).scrollIntoViewIfNeeded();
  await scene('A disclosed failure case: the model can pass its own checks and still be wrong');
  await app.locator('[class*="st-key-reveal_414_"]').getByText('Reveal hidden-plant outcome',{exact:true}).click();
  await app.getByText('Engine recommendation:',{exact:false}).last().waitFor();
  await page.waitForTimeout(6000);
  await app.getByRole('tab',{name:'Scoreboard',exact:true}).click();
  await scene('Frozen paired evaluation: outcomes, cost and recommendation coverage; historical rounds preserved');
  await page.waitForTimeout(6000);
  await app.getByRole('tab',{name:'Analyse logs',exact:true}).click();
  await scene('Live computation from a supplied CSV. This downloadable example is explicitly simulated.');
  await page.waitForTimeout(5000);
  await app.getByText('These logs use the cooling topology, one-minute cadence and units described above.',{exact:true}).click();
  await app.getByRole('button',{name:'Discover and analyse these logs',exact:true}).click();
  await scene('Running discovery and forecasts now, with later observations reserved before fitting');
  await app.getByRole('heading',{name:'Check the twin before trusting the change',exact:true}).waitFor({timeout:120000});
  await app.getByText(/1546 rows used for fitting; 360 later rows reserved/).waitFor();
  await app.getByRole('heading',{name:'Check the twin before trusting the change',exact:true}).scrollIntoViewIfNeeded();
  await scene('1,546 training rows; 360 held-out rows. Forecast checks and operating-range warnings are separate.');
  await page.waitForTimeout(7000);
  await app.getByText('Inspect held-out forecasts and model limitations',{exact:true}).click();
  await app.getByText('Temporally dependent observational forecasts;', {exact:false}).scrollIntoViewIfNeeded();
  await scene('Observed forecast coverage can expose problems; it cannot certify an intervention effect');
  await page.waitForTimeout(7000);
  await app.getByText(/Trial requires extrapolation:/).last().scrollIntoViewIfNeeded();
  await scene('Unsupported trial settings are flagged rather than silently presented as trustworthy');
  await page.waitForTimeout(6000);
  await app.getByRole('button',{name:'Download analysis JSON',exact:true}).scrollIntoViewIfNeeded();
  await scene('Download the numerical verdict, held-out audit and support evidence as JSON');
  await page.waitForTimeout(5000);
  await scene('CausalTwin — live inputs, explicit uncertainty, reproducible evidence. No field-safety claim.');
  await page.waitForTimeout(5000);
  scenes[scenes.length-1].end=(Date.now()-zero)/1000;
  if(await app.getByTestId('stException').count()) throw new Error('App exception during recording');
 }finally{
  await context.close();await browser.close();
 }
 const filename=await video.path();
 const manifest={source_url:target,recorded_utc:new Date().toISOString(),
  repo_commit:cp.execFileSync('git',['rev-parse','HEAD'],{cwd:root,encoding:'utf8'}).trim(),
  raw_video:path.relative(out,filename),trim_start_s:start,scenes:scenes.map(s=>({...s,start:s.start-start,end:s.end-start})),
  disclosure:'Silent captioned recording of actual browser actions. Replay and example CSV are simulated; CSV analysis runs live. Captions are recording overlays, not fabricated product output.'};
 fs.writeFileSync(path.join(out,'recording.json'),JSON.stringify(manifest,null,2));
 console.log('Recorded',filename,'duration',manifest.scenes.at(-1).end.toFixed(1),'seconds');
})();
