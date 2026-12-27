import json, sys
path = sys.argv[1] if len(sys.argv) > 1 else r'd:\Programming\ML-Project\ABSA_End_to_End_Unified.ipynb'
nb = json.load(open(path, encoding='utf-8'))
code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
print(f'Total cells : {len(nb["cells"])}')
print(f'Code cells  : {len(code_cells)}')
errs = []
for i, c in enumerate(code_cells):
    src = ''.join(c['source'])
    try:
        compile(src, f'code_cell_{i}', 'exec')
    except SyntaxError as e:
        errs.append((i, str(e), src.splitlines()[max(0,e.lineno-2):e.lineno+1]))
print(f'Syntax errors: {len(errs)}')
for idx, msg, ctx in errs:
    print(f'  code_cell[{idx}]: {msg}')
    for l in ctx:
        print(f'    | {l}')
