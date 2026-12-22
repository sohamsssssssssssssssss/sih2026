// Run by test_page_in_a_headless_browser against a made-up share of 60 image chips.
const {chromium} = require(process.env.PLAYWRIGHT);
(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch();
  const context = await browser.newContext({viewport: {width: 1440, height: 780}});
  const page = await context.newPage();
  const errors = [], external = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('dialog', d => { errors.push('dialog'); d.dismiss(); });
  context.on('request', r => r.url().startsWith(base) || external.push(r.url()));
  let failed = 0;
  const log = (name, ok) => { if (!ok) failed++; console.log(ok ? 'PASS' : 'FAIL', name); };
  const wait = ms => page.waitForTimeout(ms);
  const idle = async (p = page) => {
    for (let i = 0; !(await p.evaluate(() => typeof state === 'object' && !!state && ready && !pending)); i++) {
      if (i > 200) throw new Error('not idle: ' + await p.textContent('#message'));
      await p.waitForTimeout(25);
    }
  };
  const press = async (...keys) => { for (const k of keys) await page.keyboard.press(k); await page.evaluate(() => queue); };
  const cur = () => page.evaluate(() => ({...row(), index}));
  const text = id => page.textContent('#' + id);
  const exclude = async reason => { await press('c'); await page.keyboard.type(reason); await press('Enter'); };
  const reload = async () => { await page.reload(); await idle(); };
  const slow = (path, ms) => page.route(path, async route => { await wait(ms); await route.continue(); });

  await page.goto(base); await idle();
  let r = await cur();
  log('starts empty', r.index === 0 && ['trees_present', 'cloud_or_nodata', 'dominant_class', 'note'].every(k => r[k] === ''));
  log('progress', await text('progress') === 'Done 0 / 60');
  log('keys and nav on screen', await page.evaluate(() => [$('keys'), $('finish')].every(e => e.getBoundingClientRect().bottom <= innerHeight)));
  await press('Enter'); log('cannot advance empty', (await cur()).index === 0 && (await text('message')).includes('before moving on'));
  await press('1'); log('cycle', (await cur()).trees_present === '1');
  await press('Shift+Digit2'); log('dominant refused', (await text('message')).includes('marked 1'));
  await press('Shift+Digit1'); log('dominant set', (await cur()).dominant_class === 'trees');
  await press('1'); r = await cur(); log('1 to 0 clears dominant', r.trees_present === '0' && r.dominant_class === '');
  await press('2', '3', '4', '5', 'u', 'ArrowRight'); await idle(); log('advance', (await cur()).index === 1);

  // Exclusion: an existing note is not a reason, and one key never erases cells.
  await press('1', 'n'); await page.keyboard.type('unrelated, s 1 c u f'); await press('Enter');
  r = await cur(); log('typing has no shortcuts', r.note === 'unrelated, s 1 c u f' && r.index === 1);
  await press('c'); r = await cur(); log('C alone changes nothing', r.trees_present === '1' && r.cloud_or_nodata === '');
  await press('Enter'); log('empty reason refused', (await cur()).cloud_or_nodata === '');
  await press('Escape'); log('Esc cancels', await page.isHidden('#exclude') && (await cur()).trees_present === '1');
  await exclude('thick cloud'); r = await cur();
  log('excluded with reason', r.cloud_or_nodata === '1' && r.note === 'thick cloud' && r.trees_present === '' && await page.isDisabled('#class-trees'));
  await press('1'); log('locked cells', (await text('message')).includes('locked'));
  await press('u'); r = await cur(); log('unlock empty', r.trees_present === '' && !(await page.isDisabled('#class-trees')));
  await press('1', 's'); await idle(); await press('ArrowLeft'); await idle(); log('skip keeps partial', (await cur()).trees_present === '1');
  await press('=', '=', 'h');
  const t = await page.evaluate(() => [$('rgb').style.transform, $('fc').style.transform]);
  log('zoom both', t[0] === t[1] && t[0].includes('scale(2.25)'));
  await reload(); log('resume first unfinished', (await cur()).index === 1);

  // N while a save and a navigation are pending: letters must not become commands.
  await press('ArrowLeft'); await idle();
  await slow('**/api/save', 500);
  for (const k of ['1', 'Enter', 'n']) await page.keyboard.press(k);
  await page.keyboard.type('zzzzzzzzzzu12', {delay: 80}); await idle();
  r = await cur(); log('note box race', r.index === 1 && r.trees_present === '1' && r.shrub_grass_present === '' && r.note.endsWith('u12'));
  await page.unroute('**/api/save'); await press('Escape');

  // A click or drag on an image takes focus from an open box; typing must still not run as hotkeys.
  for (const [key, box] of [['n', 'note'], ['c', 'reason']]) {
    await press(key);
    const before = await cur();
    await page.click('#rgb');
    const spot = await page.locator('#fc').boundingBox();
    await page.mouse.move(spot.x + 50, spot.y + 50); await page.mouse.down(); await page.mouse.move(spot.x + 90, spot.y + 80); await page.mouse.up();
    await press('1', 'c', 'u', 's', '2', 'Shift+Digit1', 'ArrowRight');
    const now = await cur();
    log(box + ' box open, image clicked', now.index === before.index && JSON.stringify(now) === JSON.stringify(before));
    await press('Enter');
    log(box + ' box: Enter returns to it', await page.evaluate(id => document.activeElement.id === id, box));
    await press('Escape');
    log(box + ' box closed, hotkeys back', await page.evaluate(() => !['note', 'reason'].includes(document.activeElement.id)));
    await press('=');
    log(box + ' zoom key works again', await page.evaluate(() => zoom > 1));
    await press('z');
  }

  // A failed save stays visible and stops navigation and Finish until a reload.
  await press('ArrowLeft'); await idle();
  const value = (await cur()).trees_present;
  await page.route('**/api/save', route => route.abort());
  await press('1'); await page.unroute('**/api/save');
  await press('2', 's', 'ArrowRight'); await page.click('#finish'); await page.evaluate(() => queue);
  log('failed save is sticky', await page.isVisible('#broken') && (await cur()).index === 0 && await page.isHidden('#confirm'));
  await reload(); await press('ArrowLeft'); await idle();
  log('nothing lost silently', (await cur()).trees_present === value && await page.isHidden('#broken'));

  // A second tab that is behind cannot change anything.
  const other = await context.newPage(); await other.goto(base); await idle(other);
  await press('2');
  const before = await (await fetch(base + 'api/state')).json();
  await other.keyboard.press('3'); await other.evaluate(() => queue);
  const after = await (await fetch(base + 'api/state')).json();
  log('stale tab rejected', before.rev === after.rev && await other.isVisible('#broken'));
  await other.close();

  await page.click('#finish'); await page.evaluate(() => queue);
  await page.click('#confirmFinish'); await page.evaluate(() => queue); await idle();
  log('finish unfinished', (await text('message')).includes('unfinished'));

  // Fill 49 chips through the API, then the 50th by hand.
  await page.evaluate(async () => {
    let rev = (await (await fetch('/api/state')).json()).rev;
    const send = async (chip, op, value) => {
      const response = await fetch('/api/save', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({chip, op, value, rev})});
      rev = (await response.json()).rev;
    };
    for (const c of state.chips.slice(0, 49)) {
      await send(c.chip_id, 'exclude', 'made up');
      await send(c.chip_id, 'cloud', '0');
      for (const name of state.classes) await send(c.chip_id, 'cycle', name);
    }
  });
  await reload(); log('resume at 50th', (await cur()).index === 49 && await page.isHidden('#break'));
  await press('u', '1', '2', '3', '4', '5');
  log('break at 50', await text('progress') === 'Done 50 / 60' && await page.isVisible('#break'));
  await press('Enter'); await idle();
  for (let i = 50; i < 60; i++) { await press('u', '1', '2', '3', '4', '5', 'Enter'); await idle(); }
  log('all done', await text('progress') === 'Done 60 / 60');

  // Keys pressed while the next images are still loading are kept.
  await slow('**/img/**', 300);
  await press('ArrowLeft'); await idle(); await press('u');
  await exclude('made up'); await press('u'); await press('ArrowLeft'); await idle();
  for (const k of ['Enter', 'u', '1', '1']) await page.keyboard.press(k);
  await idle(); r = await cur(); log('keys during image load', r.index === 58 && r.trees_present === '0');
  await press('2', '3', '4', '5'); await page.unroute('**/img/**');

  await page.click('#finish'); await page.evaluate(() => queue);
  let state_ = await (await fetch(base + 'api/state')).json();
  log('one click does not finish', !state_.locked && await page.isVisible('#confirm'));
  await page.click('#cancelFinish'); await page.evaluate(() => queue);
  log('cancel', await page.isHidden('#confirm'));
  await page.click('#finish'); await page.click('#confirmFinish'); await page.evaluate(() => queue); await idle();
  log('finish ok', (await text('message')).includes('SHA-256'));
  await press('1'); log('locked after finish', (await text('message')).includes('LOCKED'));
  await page.setViewportSize({width: 800, height: 700});
  log('no horizontal overflow', await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  log('no page errors or external requests', !errors.length && !external.length);
  await browser.close();
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error(e); process.exit(1); });
