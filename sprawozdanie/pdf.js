// HTML -> PDF: node pdf.js wejscie.html wyjscie.pdf
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const [input, output] = process.argv.slice(2).map((p) => path.resolve(p));
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(`file://${input}`);
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({
    path: output,
    preferCSSPageSize: true,
    printBackground: true,
    outline: true,
    tagged: true,
    displayHeaderFooter: true,
    headerTemplate: '<span></span>',
    footerTemplate: `<div style="width:100%;text-align:center;font:8px Inter,sans-serif;color:#5c5c5c">
      <span class="pageNumber"></span> / <span class="totalPages"></span></div>`,
  });
  await browser.close();
})();
