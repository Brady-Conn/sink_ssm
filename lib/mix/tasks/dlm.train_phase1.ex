defmodule Mix.Tasks.Dlm.TrainPhase1 do
  use Mix.Task

  @shortdoc "Trains the Phase 1 Sinkhorn Embeddings"
  def run(_args) do
    # Ensure app is started to get config
    Mix.Task.run("app.start")

    # M1 specific defaults for EXLA backend
    gpu = EXLA.Backend

    batch_size = 16
    seq_len = 256
    key = Nx.Random.key(42) |> Nx.backend_copy(gpu)

    embeds = Nx.Random.normal(key, 0.0, 0.1, shape: {128, 512}) |> elem(0) |> Nx.backend_copy(gpu)
    m_embeds = Nx.broadcast(0.0, {128, 1024}) |> Nx.backend_copy(gpu)
    v_embeds = Nx.broadcast(0.0, {128, 1024}) |> Nx.backend_copy(gpu)
    lr = Nx.tensor(3.0e-5, type: :f32) |> Nx.backend_copy(gpu)

    # Flatten the 2D dataset to 1D for the streamer
    # Make sure this file exists or update the path
    dataset_path = "scholar_full_un_mixed_256.bin"
    unless File.exists?(dataset_path) do
      Mix.raise("Dataset file #{dataset_path} not found.")
    end

    full_dataset_2d = File.read!(dataset_path) |> :erlang.binary_to_term()
    dataset_1d = Nx.flatten(full_dataset_2d)
    data_stream = DLM.DataStreamer.build_infinite_stream(dataset_1d, batch_size, seq_len)

    total_steps = 13216
    IO.puts("🚀 IGNITION: Phase 1 SinkGD Training...")

    {final_embeds, final_m, final_v} =
      Enum.reduce(
        Enum.zip(0..(total_steps - 1), data_stream),
        {embeds, m_embeds, v_embeds},
        fn {step, batch}, {e, m, v} ->
          gpu_batch = Nx.backend_copy(batch, gpu) |> Nx.as_type(:s32)
          step_t = Nx.tensor(step, type: :f32) |> Nx.backend_copy(gpu)

          {loss, new_e, new_m, new_v} =
            DLM.ContextualEmbedTrainer.compute_grad_and_step(e, m, v, gpu_batch, step_t, lr)

          if rem(step, 100) == 0 do
            IO.puts("Step #{step} | Loss: #{Float.round(Nx.to_number(loss), 4)}")
            :erlang.garbage_collect()
          end

          {new_e, new_m, new_v}
        end
      )

    IO.puts("🎉 PHASE 1 TRAINING COMPLETE!")

    # Save
    cpu_embeds = Nx.backend_copy(final_embeds, Nx.BinaryBackend)
    cpu_m = Nx.backend_copy(final_m, Nx.BinaryBackend)
    cpu_v = Nx.backend_copy(final_v, Nx.BinaryBackend)

    dummy = Nx.broadcast(0.0, {1}) |> Nx.backend_copy(Nx.BinaryBackend)
    File.write!(
      "phase1_sinkGD_nomix_256sq3e5_13k_COMPLETE.bin",
      :erlang.term_to_binary(%{params: {cpu_embeds, cpu_m, cpu_v, dummy}})
    )
  end
end
