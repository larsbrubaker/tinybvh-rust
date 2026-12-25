// Test-only. Keep the worker's original request URL and use exactly the
// assets checked out for its C++ oracle. LIVE=1 tests the upstream host.
const path=require('node:path');
const base='https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/';
module.exports=async page=>{
  if(process.env.LIVE)return;
  for(const name of ['dragon.bin','blue_noise_128x128x8_2d.raw','strands_S_curly.data','strands_S_straight.data']){
    await page.route(base+name,route=>route.fulfill({
      path:path.join(__dirname,'../cpp-reference/testdata',name),
      headers:{'Access-Control-Allow-Origin':'*'}
    }));
  }
};
