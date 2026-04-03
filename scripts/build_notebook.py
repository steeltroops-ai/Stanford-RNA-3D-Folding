import os
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

def format_title(filename):
    """Converts '02_data_pipeline.py' into '2. Data Pipeline'"""
    name = filename.replace('.py', '')
    parts = name.split('_', 1)
    if len(parts) == 2 and parts[0].isdigit():
        num = int(parts[0])
        title = parts[1].replace('_', ' ').title()
        return f"## {num}. {title}"
    return f"## {name.replace('_', ' ').title()}"

def build_notebook(src_dir='src', output_path='colab_kaggle_notebook.ipynb'):
    nb = new_notebook()
    
    nb.cells.append(new_markdown_cell("# Stanford RNA 3D Folding\n*High-Performance Coordinate Projection Architecture*"))

    # Fetch and sort sequentially numbered scripts
    scripts = sorted([f for f in os.listdir(src_dir) if f.endswith('.py') and f[0].isdigit()])
    
    for script_name in scripts:
        prof_title = format_title(script_name)
        nb.cells.append(new_markdown_cell(prof_title))
        with open(os.path.join(src_dir, script_name), 'r', encoding='utf-8') as f:
            code = f.read()
        nb.cells.append(new_code_cell(code))
        
    with open(output_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
        
    print(f"Notebook {output_path} successfully rebuilt from {len(scripts)} source modules: {scripts}")

if __name__ == '__main__':
    build_notebook()
