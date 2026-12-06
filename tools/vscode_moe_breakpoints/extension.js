// 使用公开调试API，不改VS Code数据库、被调试源码或用户其他断点。
const vscode = require('vscode');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

function activate(context) {
    const output = vscode.window.createOutputChannel('JK-EP Breakpoints');
    context.subscriptions.push(output);
    function manifests() {
        return (vscode.workspace.workspaceFolders || []).flatMap(folder => [
            path.join(folder.uri.fsPath, '.vscode', 'moe-breakpoints.json'),
            path.join(folder.uri.fsPath, 'jkep', '.vscode', 'moe-breakpoints.json')
        ]).filter(file => fs.existsSync(file));
    }
    async function install(force = false) {
        for (const file of manifests()) {
            const source = fs.readFileSync(file, 'utf8');
            const digest = crypto.createHash('sha256').update(source).digest('hex');
            const key = 'installed:' + file;
            if (!force && context.workspaceState.get(key) === digest) continue;
            const config = JSON.parse(source);
            const added = [];
            for (const item of config.breakpoints) {
                const lines = fs.readFileSync(item.path, 'utf8').split(/\r?\n/);
                if (!lines[item.line - 1] || !lines[item.line - 1].includes(item.anchor)) {
                    throw new Error('断点源码已变化，请重新准备：' + item.path + ':' + item.line);
                }
                const uri = vscode.Uri.file(item.path);
                const present = vscode.debug.breakpoints.some(bp => bp instanceof vscode.SourceBreakpoint &&
                    bp.location.uri.fsPath === uri.fsPath && bp.location.range.start.line === item.line - 1);
                if (present) continue;
                const location = new vscode.Location(uri, new vscode.Position(item.line - 1, 0));
                added.push(new vscode.SourceBreakpoint(location, item.enabled !== false, item.condition, item.hitCondition));
            }
            vscode.debug.addBreakpoints(added);
            const configured = config.breakpoints.map(item => {
                const bp = vscode.debug.breakpoints.find(bp => bp instanceof vscode.SourceBreakpoint &&
                    bp.location.uri.fsPath === item.path && bp.location.range.start.line === item.line - 1);
                if (!bp) throw new Error('断点未进入VS Code模型：' + item.path);
                return {label: item.label, path: item.path, line: item.line, enabled: bp.enabled,
                    condition: bp.condition, hitCondition: bp.hitCondition, logMessage: bp.logMessage};
            });
            fs.writeFileSync(path.join(path.dirname(file), 'moe-breakpoints-status.json'),
                JSON.stringify({status: 'installed', added: added.length, installedAt: new Date().toISOString(),
                    colorTheme: vscode.workspace.getConfiguration('workbench').get('colorTheme'),
                    colorCustomizations: vscode.workspace.getConfiguration('workbench').get('colorCustomizations'),
                    breakpoints: configured}, null, 2) + '\n');
            await context.workspaceState.update(key, digest);
            output.appendLine('已设置 ' + configured.length + ' 个学习断点：' + file);
        }
    }
    const safeInstall = async force => {
        try { await install(force); }
        catch (error) { output.appendLine(String(error)); vscode.window.showErrorMessage('JK-EP断点设置失败：' + error.message); }
    };
    context.subscriptions.push(vscode.commands.registerCommand('jkep.installMoeBreakpoints', () => safeInstall(true)));
    // manifest更新后自动补入新位置，保留已有断点的手工启用状态/条件。
    for (const folder of vscode.workspace.workspaceFolders || []) {
        for (const pattern of ['.vscode/moe-breakpoints.json', 'jkep/.vscode/moe-breakpoints.json']) {
            const watcher = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(folder, pattern));
            context.subscriptions.push(watcher, watcher.onDidChange(() => safeInstall(true)),
                watcher.onDidCreate(() => safeInstall(true)));
        }
    }
    context.subscriptions.push(vscode.debug.registerDebugConfigurationProvider('debugpy', {
        async resolveDebugConfiguration(folder, config) {
            if (config.name && config.name.includes('预设断点')) await install(false);
            return config;
        }
    }));
    return safeInstall(false);
}

module.exports = {activate};
