```sh
uv run python ./01_prepare_data.py --input data/*.json
uv run python ./02_fit_curves.py data
uv run python ./03_train_lstm_points.py
uv run python ./04_train_lstm_bezier.py
uv run python ./05_train_nat_points.py
uv run python ./06_train_nat_bezier.py
uv run python ./07_train_dec_points.py
uv run python ./08_train_dec_bezier.py
uv run python ./09_train_flow_points.py
uv run python ./10_train_flow_bezier.py
uv run python ./02_fit_curves.py generated work/samples/*_points.pkl
uv run python ./11_render_brush.py --viz-max 272 --speed 0.8 --anim-scale 2 --animate mp4 --time-map work/samples/*_bezier.pkl
uv run python ./12_render_diffbrush.py --viz-max 272 --speed 0.8 --anim-scale 2 --animate mp4 --time-map work/samples/*_bezier.pkl
```
