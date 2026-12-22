// Start the standalone build with the static assets it intentionally leaves separate.
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const standalone = path.join(root, '.next', 'standalone');
if (!fs.existsSync(path.join(standalone, 'server.js'))) {
  console.error('No standalone build found. Run npm run build first.');
  process.exit(1);
}
fs.cpSync(path.join(root, '.next', 'static'), path.join(standalone, '.next', 'static'), {recursive:true});
process.env.HOSTNAME = process.env.HOSTNAME || '127.0.0.1';
require(path.join(standalone, 'server.js'));
