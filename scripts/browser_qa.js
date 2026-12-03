// Run using the Playwright skill executor, or an environment with Playwright installed.
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');

const target = process.env.TARGET_URL || 'http://localhost:8510';
const root = process.env.PROJECT_ROOT || process.cwd();

(async () => {
 const browser = await chromium.launch({headless:false});
 const context = await browser.newContext({viewport:{width:1440,height:1000}});
 const page = await context.newPage();
 page.setDefaultTimeout(30000);
 try {
  await page.goto(target,{waitUntil:'domcontentloaded'});
  const app = target.includes('streamlit.app') ? page.frameLocator('iframe').first() : page;
  await app.getByRole('heading',{name:'CausalTwin: Robust Decisions',exact:true}).waitFor({timeout:60000});
  for(const name of ['Incident','Scoreboard','Real data','Language-model checks','Analyse logs']) {
   await app.getByRole('tab',{name,exact:true}).click();
   if(await app.getByTestId('stException').count()) throw new Error('App exception on '+name);
  }
  await app.getByText('Upload my cooling logs',{exact:true}).click();
  const file = app.locator('input[type=file]');
  await file.setInputFiles({name:'invalid.csv',mimeType:'text/csv',buffer:Buffer.from('rk\n1\n2\n')});
  await app.getByText(/Provide 300/).waitFor();
  console.log('PASS malformed CSV rejected');
  await file.setInputFiles(path.join(root,'data/example_cooling.csv'));
  await app.getByText(/Validated 1906 rows/).waitFor();
  await app.getByText('These logs use the cooling topology, one-minute cadence and units described above.',{exact:true}).click();
  await app.getByRole('button',{name:'Discover and analyse these logs',exact:true}).click();
  await app.getByRole('heading',{name:'Check the twin before trusting the change',exact:true}).waitFor({timeout:120000});
  await Promise.race([
   app.getByText(/1546 rows used for fitting; 360 later rows reserved/).waitFor(),
   app.getByTestId('stException').waitFor().then(async()=>{throw new Error(await app.getByTestId('stException').innerText());})
  ]);
  console.log('PASS actual CSV upload, live discovery and chronological audit');
  const downloadWait = page.waitForEvent('download');
  await app.getByRole('button',{name:'Download analysis JSON',exact:true}).click();
  const download = await downloadWait;
  const artifact = path.join(root,'results/browser_analysis_export.json');
  await download.saveAs(artifact);
  const json = JSON.parse(fs.readFileSync(artifact,'utf8'));
  if(json.ground_truth_available !== false || !json.audit || json.withheld_rows !== 360) throw new Error('Invalid export contract');
  console.log('PASS export contains audit and no claimed field truth');
  await page.setViewportSize({width:390,height:844});
  await app.getByRole('heading',{name:'Check the twin before trusting the change',exact:true}).scrollIntoViewIfNeeded();
  await page.screenshot({path:path.join(root,'results/readiness_mobile.png')});
  const overflow=await (target.includes('streamlit.app') ? page.frames().find(f=>f.url().includes('streamlit.app')&&f!==page.mainFrame()) : page.mainFrame())
     .evaluate(()=>document.documentElement.scrollWidth > window.innerWidth+2);
  if(overflow) throw new Error('Horizontal page overflow at mobile width');
  if(await app.getByTestId('stException').count()) throw new Error('App exception after interaction');
  console.log('PASS mobile layout and no Streamlit exceptions');
 } finally {await context.close();await browser.close();}
})();
