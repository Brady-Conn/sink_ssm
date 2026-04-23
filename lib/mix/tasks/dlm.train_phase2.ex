defmodule Mix.Tasks.Dlm.TrainPhase2 do
  use Mix.Task

  @shortdoc "Trains the Phase 2 Sinkhorn SSM"
  def run(_args) do
    Mix.Task.run("app.start")

    gpu = EXLA.Backend

    run_prefix  = "v38_DLM_Phase_2_6_sinkATWD_256_nomix_3e5"  
    total_steps = 60000

    {load_path, start_step} = DLM.CheckpointManager.get_resume_state(run_prefix)

    if start_step == :completed do
      IO.puts("✅ This run has already reached #{total_steps} steps. Exiting.")
    else
      phase1_path = "phase1_sinkGD_nomix_repul_256sq3e5_13k_COMPLETE.bin"
      unless File.exists?(phase1_path) do
        Mix.raise("Phase 1 manifold file #{phase1_path} not found.")
      end

      %{params: phase1_p} = File.read!(phase1_path) |> :erlang.binary_to_term()
      {cpu_embeds, _w1, _w2, _key} = phase1_p
      
      frozen_map = cpu_embeds |> Nx.backend_copy(gpu) |> DLM.Loss.l2_normalize()
      IO.puts("🌌 Phase 1 Frozen Manifold Loaded & Normalized!")

      batch_size = 32
      seq_len = 256  

      dataset_path = "scholar_full_un_mixed_256.bin"
      unless File.exists?(dataset_path) do
        Mix.raise("Dataset file #{dataset_path} not found.")
      end

      IO.puts("🧠 Loading LPSSM 256seqlen training data CPU Memory...")
      dataset_2d = File.read!(dataset_path) |> :erlang.binary_to_term()
      dataset = Nx.flatten(dataset_2d)
      data_stream = DLM.DataStreamer.build_infinite_stream(dataset, batch_size, seq_len)

      {starting_params, initial_key} =
        if load_path == :fresh do
          IO.puts("✨ Igniting brand new Genesis weights for #{run_prefix}...")
          DLM.PhysicsGenesis.ignite(Nx.Random.key(System.system_time()))
        else
          IO.puts("✨ Loading Weights from #{load_path}...")
          loaded_p = File.read!(load_path) |> :erlang.binary_to_term()
          {loaded_p, Nx.Random.key(System.system_time())}
        end

        {m, v, _step_count} = DLM.PhysicsGenesis.init_optimizer(starting_params)
      
        p = DLM.Tree.map(starting_params, &Nx.backend_copy(&1, gpu))
        m = DLM.Tree.map(m, &Nx.backend_copy(&1, gpu))
        v = DLM.Tree.map(v, &Nx.backend_copy(&1, gpu))
        step_count = Nx.tensor(start_step) |> Nx.backend_copy(gpu)

        initial_h = Nx.broadcast(0.0, {batch_size, 512}) |> Nx.as_type(:f32) |> Nx.backend_copy(gpu)
      
        {final_p, _m, _v, _key, _step, _final_h} =
          Enum.reduce(Enum.zip(start_step..(total_steps - 1), data_stream), {p, m, v, initial_key, step_count, initial_h}, fn {step, cpu_batch}, {cp, cm, cv, cur_key, c_step, c_h} ->        
            gpu_batch = Nx.backend_copy(cpu_batch, gpu)
            
            base_lr = 3.0e-5
            min_lr = 3.0e-6
            warmup_steps = 600
            
            current_lr = 
              if step < warmup_steps do
                base_lr * (step / warmup_steps)
              else
                progress = min(max((step - warmup_steps) / (total_steps - warmup_steps), 0.0), 1.0)
                min_lr + 0.5 * (base_lr - min_lr) * (1.0 + :math.cos(:math.pi() * progress))
              end
            
            lr_tensor = Nx.tensor(current_lr, type: :f32) |> Nx.backend_copy(gpu)
      
            split_keys = Nx.Random.split(cur_key)
            next_key = split_keys[1]
            
            {loss_tensor, fwd_tensor, retro_tensor, grads, h_new} = DLM.Phase2Trainer.compute_grad(
              cp, gpu_batch, c_h, frozen_map
            )
      
            loss_vals = if rem(step, 50) == 0 do
              {Nx.to_number(loss_tensor), Nx.to_number(fwd_tensor), Nx.to_number(retro_tensor)}
            else
              {0.0, 0.0, 0.0}
            end
      
            {up_p, up_m, up_v, up_step} = DLM.AdamSinkHybrid.update(cp, grads, cm, cv, c_step, lr_tensor)
      
            if rem(step, 50) == 0 do
              {tot_v, fwd_v, ret_v} = loss_vals
              {a, bu, bv, cu, cv, du, dv, vw, vb, rb, rw, tw} = up_p
              a_norm = a |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              bu_norm = bu |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              bv_norm = bv |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              cu_norm = cu |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              cv_norm = cv |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              du_norm = du |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              dv_norm = dv |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              vw_norm = vw |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              vb_norm = vb |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              rb_norm = rb |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              rw_norm = rw |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              tw_norm = tw |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number() |> Float.round(4)
              
              IO.puts("➡️ Step #{step} | Total: #{Float.round(tot_v, 4)} | FWD: #{Float.round(fwd_v, 4)} | RETRO: #{Float.round(ret_v, 4)} | LR: #{Float.round(current_lr, 6)}")
              IO.puts("Weight Norms 1: a #{a_norm} | bu #{bu_norm} | bv #{bv_norm} | cu #{cu_norm} | cv #{cv_norm} | tw #{tw_norm}")
              IO.puts("Weight Norms 2: du #{du_norm} | dv #{dv_norm} | rw #{rw_norm} | rb #{rb_norm} | vw #{vw_norm} | vb #{vb_norm}")
              :erlang.garbage_collect()
            end
      
            if rem(step, 1000) == 0 and step > 0 do
              IO.puts("💾 Checkpoint reached! Saving Step #{step}...")
              cpu_snapshot = DLM.Tree.map(up_p, &Nx.backend_copy(&1, Nx.BinaryBackend))
              filename = "#{run_prefix}_checkpoint_step_#{step}.bin"
              File.write!(filename, :erlang.term_to_binary(cpu_snapshot)) 
            end
      
            {up_p, up_m, up_v, next_key, up_step, h_new}
        end)

      IO.puts("💾 Saving Final Gated Physics Engine Weights...")
      good_params = DLM.Tree.map(final_p, &Nx.backend_transfer(&1, Nx.BinaryBackend))
      File.write!("#{run_prefix}_final.bin", :erlang.term_to_binary(good_params))
      IO.puts("✅ Resaved with clean CPU tensors")
      IO.puts("✅ Physics Engine Training Complete!")
    end
  end
end
