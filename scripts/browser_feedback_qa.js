const {chromium}=require('playwright');
const fs=require('node:fs');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch({headless:true});
 const page=await browser.newPage({viewport:{width:1440,height:1000}});
 page.setDefaultTimeout(30000);
 const root=path.join(process.env.PROJECT_ROOT||process.cwd(),'results');
 const target=process.env.TARGET_URL||'http://localhost:8513';
 try{
  await page.goto(target,{waitUntil:'domcontentloaded'});
  await page.getByRole('heading',{name:'CausalTwin: Robust Decisions',exact:true}).waitFor({timeout:60000});
  await page.getByRole('tab',{name:'Act, observe, correct',exact:true}).click();
  const complete=fs.existsSync(root+'/feedback_results.json');
  if(complete){
   await page.getByText('Initial absolute command:',{exact:false}).waitFor();
   const waiting=page.waitForEvent('download');
   await page.getByRole('button',{name:'Download feedback model explanation',exact:true}).click();
   const artifact=await waiting;await artifact.saveAs(root+'/feedback_browser_model_export.json');
   const model=JSON.parse(fs.readFileSync(root+'/feedback_browser_model_export.json','utf8'));
   if('p_fail' in model||model.execution_authorized!==false)throw Error('Hidden outcome or inferred authorization in model export');
   await page.getByText('Reveal feedback simulator outcome',{exact:true}).click();
   await page.getByText(/Simulated whole-episode failure risk/i).waitFor();
   console.log('PASS completed feedback replay, model-only export and explicit simulator reveal');
  }else{
   await page.getByText(/Feedback comparison pending/).waitFor();
   console.log('PASS pending feedback state');
  }
  if(await page.getByTestId('stException').count())throw Error('Streamlit exception');
  await page.screenshot({path:root+'/feedback_ui_desktop.png'});
  await page.setViewportSize({width:390,height:844});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2))throw Error('Mobile overflow');
  await page.screenshot({path:root+'/feedback_ui_mobile.png'});
  console.log('PASS desktop/mobile, no overflow or Streamlit exception');
 }finally{await browser.close();}
})();
