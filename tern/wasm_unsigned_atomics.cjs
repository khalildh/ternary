// Supplement Emscripten's unsignPointers pass: it omits Atomics heap indices.
// Locate expressions through its own parser; never change signed tensor data.
const fs = require('node:fs');
const {createRequire} = require('node:module');
const [optimizer, source] = process.argv.slice(2);
const acorn = createRequire(optimizer)('acorn');
const input = fs.readFileSync(source, 'utf8');
const ast = acorn.parse(input, {ecmaVersion: 'latest', sourceType: 'module'});
const edits = [];
function walk(node) {
  if (!node || typeof node !== 'object') return;
  if (node.type === 'CallExpression' && node.callee.type === 'MemberExpression' &&
      node.callee.object.name === 'Atomics' && node.arguments.length >= 2 &&
      node.arguments[0].type === 'Identifier' &&
      /^HEAP(?:U?\d+|F\d+)$/.test(node.arguments[0].name)) {
    const index = node.arguments[1];
    const unsigned = index.type === 'BinaryExpression' && index.operator === '>>'
      ? `(${input.slice(index.left.start, index.left.end)}) >>> (${input.slice(index.right.start, index.right.end)})`
      : `(${input.slice(index.start, index.end)}) >>> 0`;
    edits.push({start: index.start, end: index.end, text: unsigned});
  }
  for (const value of Object.values(node)) {
    if (Array.isArray(value)) value.forEach(walk);
    else if (value && typeof value === 'object') walk(value);
  }
}
walk(ast);
let output = input;
for (const edit of edits.sort((a,b) => b.start - a.start)) {
  output = output.slice(0, edit.start) + edit.text + output.slice(edit.end);
}
fs.writeFileSync(source, output);
