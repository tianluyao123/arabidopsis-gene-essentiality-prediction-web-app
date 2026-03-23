from flask import Flask, render_template, request, jsonify
import inference
from Bio import SeqIO
import io
import os

app = Flask(__name__)

print("=" * 60)
print("🧬 基因必需性预测系统 - 启动中")
print("=" * 60)
inference.init_predictor()
print("=" * 60)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        results = []

        if inference.predictor is None:
            return jsonify({"error": "模型尚未加载完成，请稍后再试"}), 500

        if 'file' in request.files and request.files['file'].filename:
            file = request.files['file']
            content = file.read().decode('utf-8')
            fasta_io = io.StringIO(content)
            for record in SeqIO.parse(fasta_io, "fasta"):
                seq_id = record.id
                cds_seq = str(record.seq)
                result = inference.predictor.predict(cds_seq, aa_seq="")
                results.append({
                    "id": seq_id,
                    "length": len(cds_seq),
                    **result
                })

        elif 'sequence' in request.form and request.form['sequence']:
            seq_text = request.form['sequence'].strip()

            if seq_text.startswith('>'):
                fasta_io = io.StringIO(seq_text)
                for record in SeqIO.parse(fasta_io, "fasta"):
                    result = inference.predictor.predict(str(record.seq), aa_seq="")
                    results.append({
                        "id": record.id,
                        "length": len(record.seq),
                        **result
                    })
            else:
                pure_seq = seq_text.replace(' ', '').replace('\n', '').upper()
                result = inference.predictor.predict(pure_seq, aa_seq="")
                results.append({
                    "id": "Input_Sequence",
                    "length": len(pure_seq),
                    **result
                })
        else:
            return jsonify({"error": "请提供序列或文件"}), 400

        return jsonify({
            "success": True,
            "count": len(results),
            "results": results
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


if __name__ == '__main__':
    print("\n启动服务器...")
    # Render 使用环境变量 PORT，默认 5000
    port = int(os.environ.get('PORT', 5000))
    print(f"请在浏览器访问: http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
