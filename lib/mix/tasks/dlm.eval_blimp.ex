defmodule Mix.Tasks.Dlm.EvalBlimp do
  use Mix.Task

  @shortdoc "Runs BLiMP batched evaluation"
  def run(_args) do
    Mix.Task.run("app.start")

    gpu = EXLA.Backend

    IO.puts("🌌 Loading Phase 1 Frozen Manifold...") 
    phase1_path = "phase1_sinkGD_nomix_repul_256sq3e5_13k_COMPLETE.bin"
    unless File.exists?(phase1_path) do
      Mix.raise("Phase 1 manifold file #{phase1_path} not found.")
    end

    %{params: {cpu_embeds, _, _, _}} = File.read!(phase1_path) |> :erlang.binary_to_term()
    frozen_map = cpu_embeds |> Nx.backend_copy(gpu) |> DLM.Loss.l2_normalize()

    IO.puts("⚙️ Loading Phase 2.6 SinkhornSSM...")
    checkpoint_path = "v38_DLM_Phase_2_6_sinkATWD_256_nomix_6e5_checkpoint_step_12000.bin"
    unless File.exists?(checkpoint_path) do
      Mix.raise("Checkpoint file #{checkpoint_path} not found.")
    end

    phase2_p = File.read!(checkpoint_path) |> :erlang.binary_to_term()
    p = DLM.Tree.map(phase2_p, &Nx.backend_copy(&1, gpu))

    IO.puts("🔥 Pre-warming Batched JIT compiler (Shape: {32, 256})...")
    warmup_input  = Nx.broadcast(1, {32, 256}) |> Nx.as_type(:s32) |> Nx.backend_copy(gpu)
    warmup_target = Nx.broadcast(1, {32, 256}) |> Nx.as_type(:s32) |> Nx.backend_copy(gpu)
    warmup_len    = Nx.broadcast(256, {32})    |> Nx.as_type(:s32) |> Nx.backend_copy(gpu)
    h_init_warm   = Nx.broadcast(0.0, {32, 512}) |> Nx.backend_copy(gpu)

    DLM.Phase2Eval.compute_sentence_loss(warmup_input, warmup_target, warmup_len, h_init_warm, p, frozen_map)
    IO.puts("✅ Batched JIT warm, starting eval...\n")

    run_blimp = fn path ->
      pairs =
        File.read!(path)
        |> String.split("\n", trim: true)
        |> Enum.map(&Jason.decode!/1)

      total_pairs = length(pairs)
      pairs_per_batch = 16

      {passes, total_loss_diff} =
        pairs
        |> Enum.chunk_every(pairs_per_batch)
        |> Enum.reduce({0, 0.0}, fn chunk, {acc_passes, acc_diff} ->
          
          flat_data =
            Enum.flat_map(chunk, fn pair ->
              good_chars = pair["sentence_good"] |> to_charlist()
              bad_chars  = pair["sentence_bad"]  |> to_charlist()

              good_len = length(good_chars) - 1
              bad_len  = length(bad_chars)  - 1

              good_t = Nx.tensor(good_chars, type: :s32)
              bad_t  = Nx.tensor(bad_chars,  type: :s32)

              good_pad = 256 - good_len
              bad_pad  = 256 - bad_len

              good_in = Nx.slice_along_axis(good_t, 0, good_len) |> Nx.pad(1, [{0, good_pad, 0}])
              good_tg = Nx.slice_along_axis(good_t, 1, good_len) |> Nx.pad(1, [{0, good_pad, 0}])

              bad_in = Nx.slice_along_axis(bad_t, 0, bad_len) |> Nx.pad(1, [{0, bad_pad, 0}])
              bad_tg = Nx.slice_along_axis(bad_t, 1, bad_len) |> Nx.pad(1, [{0, bad_pad, 0}])

              [
                {good_in, good_tg, good_len},
                {bad_in, bad_tg, bad_len}
              ]
            end)

          actual_sentences = length(flat_data)

          batch_input  = flat_data |> Enum.map(&elem(&1, 0)) |> Nx.stack() |> Nx.backend_copy(gpu)
          batch_target = flat_data |> Enum.map(&elem(&1, 1)) |> Nx.stack() |> Nx.backend_copy(gpu)
          batch_lens   = flat_data |> Enum.map(&elem(&1, 2)) |> Nx.tensor(type: :s32) |> Nx.backend_copy(gpu)
          
          h_init = Nx.broadcast(0.0, {actual_sentences, 512}) |> Nx.backend_copy(gpu)

          losses = DLM.Phase2Eval.compute_sentence_loss(
            batch_input, batch_target, batch_lens, h_init, p, frozen_map
          )

          losses_list = Nx.to_flat_list(losses)

          {chunk_passes, chunk_diff} =
            losses_list
            |> Enum.chunk_every(2)
            |> Enum.reduce({0, 0.0}, fn [g_loss, b_loss], {p_acc, d_acc} ->
              new_p = if g_loss < b_loss, do: p_acc + 1, else: p_acc
              {new_p, d_acc + (b_loss - g_loss)}
            end)

          :erlang.garbage_collect(self())

          {acc_passes + chunk_passes, acc_diff + chunk_diff}
        end)

      accuracy   = (passes / total_pairs) * 100.0
      avg_margin = total_loss_diff / total_pairs
      name       = Path.basename(path, ".jsonl")

      {name, accuracy, avg_margin, passes, total_pairs}
    end

    dataset_files = Path.wildcard("./data/blimp_filtered/*.jsonl") |> Enum.sort()
    total_files   = length(dataset_files)

    if total_files == 0 do
      Mix.raise("No dataset files found in ./data/blimp_filtered/")
    end

    IO.puts("🚀 Running BLiMP batched eval across #{total_files} datasets...\n")

    results =
      dataset_files
      |> Enum.with_index(1)
      |> Enum.map(fn {path, idx} ->
        IO.puts("  [#{idx}/#{total_files}] #{Path.basename(path)}...")
        result = run_blimp.(path)
        :erlang.garbage_collect(self())
        result
      end)

    sorted = Enum.sort_by(results, fn {_, acc, _, _, _} -> acc end, :desc)

    IO.puts("\n")
    IO.puts(String.duplicate("=", 70))
    IO.puts("🏆 BLIMP BATCH RESULTS — sorted by accuracy")
    IO.puts(String.duplicate("=", 70))
    IO.puts(String.pad_trailing("Dataset", 48) <> "Accuracy   Margin")
    IO.puts(String.duplicate("-", 70))

    Enum.each(sorted, fn {name, acc, margin, passes, total} ->
      flag = cond do
        acc >= 60.0 -> "✅"
        acc <= 40.0 -> "❌"
        true        -> "〰️"
      end
      IO.puts("#{flag} #{String.pad_trailing(name, 46)} #{String.pad_leading("#{Float.round(acc, 1)}%", 7)} (#{passes}/#{total})   #{Float.round(margin, 4)}")
    end)

    IO.puts(String.duplicate("-", 70))

    avg_acc = results |> Enum.map(fn {_, acc, _, _, _} -> acc end) |> Enum.sum() |> Kernel./(total_files)
    IO.puts("📊 Overall average accuracy: #{Float.round(avg_acc, 2)}%")
    IO.puts(String.duplicate("=", 70))
  end
end
