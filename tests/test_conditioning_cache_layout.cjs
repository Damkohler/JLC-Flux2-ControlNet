const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function fixture() {
    const frames = [], alerts = [];
    let extension;
    const context = {window: {comfyAPI: {app: {app: {registerExtension: e => extension = e}}}, alert: m => alerts.push(m)},
        requestAnimationFrame: f => frames.push(f)};
    vm.createContext(context);
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../web/jlc_flux2_conditioning_cache_prep.js'), 'utf8'), context);
    const node = {widgets: [{name: 'reference_count', value: 1}, {name: 'control_count', value: 1},
        {name: 'use_inpaint', value: false}, {name: 'input_connection_contract', value: ''}],
        inputs: [{name: 'vae', link: 11}, {name: 'reference_image_1', link: 12}, {name: 'empty_flux2_latent', link: 13}, {name: 'control_image_1', link: 14}],
        size: [260, 100], graph: {links: {}, setDirtyCanvas() {}},
        addInput(name, type) {this.inputs.push({name, type, link: null});},
        removeInput(index) {assert.equal(this.inputs[index].link, null); this.inputs.splice(index, 1);},
        addWidget(type, name, value, callback) {const w = {type, name, value, callback};this.widgets.push(w);return w;},
        computeSize() {return [260, 100];}, setSize(s) {this.size = s;}, setDirtyCanvas() {}};
    return {node, alerts, context, extension: () => extension, flush() {while (frames.length) frames.shift()();},
        call(expression) {context.node = node;return vm.runInContext(expression, context);}};
}

test('applying unchanged layout preserves socket identity, order and wires', () => {
    const f = fixture(); const before = [...f.node.inputs];
    assert.equal(f.call('reconcileInputs(node)'), true);
    before.forEach((input, i) => assert.equal(f.node.inputs[i], input));
    assert.deepEqual(f.node.inputs.map(i => i.link), [11, 12, 13, 14]);
});

test('connected stale input blocks removal without any topology mutation', () => {
    const f = fixture();const before = [...f.node.inputs];
    f.node.widgets.find(w => w.name === 'control_count').value = 0;
    assert.equal(f.call('reconcileInputs(node)'), false);
    assert.deepEqual(f.node.inputs, before);assert.equal(f.alerts.length, 1);
});

test('pending creation callback cannot reshape a configured or pasted graph', async () => {
    const f = fixture();class Node {}
    await f.extension().beforeRegisterNodeDef(Node, {name: 'JLCFlux2ConditioningCachePrep'});
    Object.setPrototypeOf(f.node, Node.prototype);
    f.node.onNodeCreated();
    f.node.inputs.push({name: 'reference_image_2', link: 22});
    const restored = [...f.node.inputs];
    f.node.onConfigure(); f.flush();
    assert.deepEqual(f.node.inputs, restored);
    const contract = JSON.parse(f.node.widgets.find(w => w.name === 'input_connection_contract').value);
    assert.equal(contract.wired.reference_image_2, true);
    assert.equal(f.alerts.length, 0);
});

test('new unconfigured node adds requested sockets, serialization refreshes contract', async () => {
    const f = fixture();f.node.inputs = [{name: 'vae', link: 11}];class Node {}
    await f.extension().beforeRegisterNodeDef(Node, {name: 'JLCFlux2ConditioningCachePrep'});
    Object.setPrototypeOf(f.node, Node.prototype);f.node.onNodeCreated();f.flush();
    assert.deepEqual(f.node.inputs.map(i => i.name), ['vae', 'empty_flux2_latent', 'reference_image_1', 'control_image_1']);
    f.node.inputs[2].link = 42;
    const storage = f.node.widgets.find(w => w.name === 'input_connection_contract');
    assert.equal(JSON.parse(storage.serializeValue()).wired.reference_image_1, true);
});
