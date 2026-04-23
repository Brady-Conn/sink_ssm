defmodule BabyLM.ScholarParser do
  @sequence_length 256 

  @datasets %{
    childes: ["childes.train.txt"], 
    bnc: ["bnc_spoken.train.txt"],
    switchboard: ["switchboard.train.txt"],
    subtitles: ["open_subtitles.train.txt"], 
    wiki: ["simple_wiki.train.txt"],
    gutenberg: ["gutenberg.train.txt"]
  }

  def generate_dataset_shards(directory_path) do
    IO.puts("\n🔪 Slicing dataset into continuous document shards...")

    Enum.each(@datasets, fn {dataset_name, files} ->
      Enum.each(files, fn file ->
        process_and_save_shard(directory_path, dataset_name, file)
      end)
    end)

    IO.puts("\n🎉 All dataset shards successfully generated!")
  end

  defp process_and_save_shard(dir, dataset_name, file) do
    path = Path.join(dir, file)
    
    if File.exists?(path) do
      IO.puts("  ✅ Processing #{file} [Domain: #{dataset_name}]")
      
      # 1. Read the raw text
      raw_text = File.read!(path)

      # 2. Apply Domain-Specific Cleaning (The new routing switch)
      cleaned_text = clean_text(dataset_name, raw_text)

      # 3. Normalize ASCII, Chunk, and Filter
      chunks =
        cleaned_text
        |> String.to_charlist()
        |> Enum.map(&normalize_char/1)
        |> Enum.chunk_every(@sequence_length, @sequence_length, :discard)
        |> Enum.filter(fn chunk -> 
          Enum.count(chunk, &(&1 == 1)) < 8   # Less than 3% replacement tokens
        end)

      # 4. Pack into Nx Tensor and Save
      if length(chunks) > 0 do
        dataset_tensor = 
          Nx.tensor(chunks, type: :u8)
          |> Nx.backend_transfer(Nx.BinaryBackend) 
        
        # Output format: shard_childes_childes.train.txt_256.bin
        out_filename = "shard_#{dataset_name}_#{file}_256.bin"
        File.write!(out_filename, :erlang.term_to_binary(dataset_tensor))
        IO.puts("     📦 Saved #{length(chunks)} sequences to #{out_filename}")
      else
        IO.puts("     ⚠️ Warning: #{file} resulted in 0 valid chunks after filtering.")
      end

    else
      IO.puts("  ❌ Missing #{file} (Skipping...)")
    end
  end

  # =========================================================================
  # 🧹 DOMAIN-SPECIFIC CLEANING PROTOCOLS
  # =========================================================================

  defp clean_text(:childes, raw_text) do
    raw_text
    # 1. Strip Action Descriptors: Matches anything between brackets [like this]
    # The 's' modifier allows it to match across newlines just in case.
    # We replace with a space to prevent accidentally merging adjacent words.
    |> String.replace(~r/\[.*?\]/s, " ")
    
    # 2. Strip Speaker Tags: Matches an asterisk, uppercase letters, and a colon (*MOT:)
    |> String.replace(~r/\*[A-Z]+:/, " ")
    
    # 3. The Great Collapse: Turns all newlines, tabs, and multiple spaces into a single space
    |> String.replace(~r/\s+/, " ")
    
    # 4. Clean up any trailing/leading artifacts
    |> String.trim()
  end

  defp clean_text(:switchboard, raw_text) do
    raw_text
    # 1. Strip Speaker Tags: Matches a single uppercase letter followed by a colon (e.g., A:, B:)
    # Replacing with a space ensures we don't accidentally fuse words together across line breaks.
    |> String.replace(~r/[A-Z]:/, " ")
    
    # 2. The Great Collapse: Crushes newlines, tabs, and multi-spaces into a single space
    |> String.replace(~r/\s+/, " ")
    
    # 3. Clean up any trailing/leading artifacts
    |> String.trim()
  end

  defp clean_text(:wiki, raw_text) do
    raw_text
    # 1. Clean Wikipedia Headers: Matches `= = = Title = = =` or `== Title ==`
    # We capture the title text (\1) and replace the equals signs with the title plus a period.
    # The (?:=\s*){2,} matches 2 or more equals signs, even if separated by spaces.
    |> String.replace(~r/(?:=\s*){2,}([^=]+?)(?:\s*=){2,}/, "\\1.")
    
    # 2. The Great Collapse: Crushes newlines, tabs, and multi-spaces into a single space
    |> String.replace(~r/\s+/, " ")
    
    # 3. Clean up any trailing/leading artifacts
    |> String.trim()
  end

  defp clean_text(:gutenberg, raw_text) do
    raw_text
    # 1. The Corpus-Safe Index Guillotine: 
    # Matches "INDEX", then deletes everything until it hits the start of a new chapter, 
    # the end of a book, the next PG marker, or the end of the file.
    # The 's' modifier allows it to match across newlines, 'i' makes it case-insensitive.
    |> String.replace(~r/\nINDEX\s*\n.*?(?=\nCHAPTER|\nTHE END\.|\n=\s*=\s*=|\z)/is, " ")
    
    # 2. Remove the "FOOTNOTES:" section headers
    |> String.replace(~r/FOOTNOTES:\s*\n/i, " ")
    
    # 3. Strip Footnote Definitions: Removes the entire line if it starts with a bracketed number.
    # The 'm' modifier makes ^ and $ match the start/end of individual lines.
    |> String.replace(~r/^\[\d+\].*$/m, " ")
    
    # 4. Strip Inline Footnotes: Removes the bracketed numbers from inside normal sentences.
    |> String.replace(~r/\[\d+\]/, "")
    
    # 5. Strip Illustration Tags: Removes [Illustration: ...] and [Frontispiece: ...]
    |> String.replace(~r/\[(?:Illustration|Frontispiece):.*?\]/i, " ")

    # 6. Strip Asterisk Page Breaks: Matches 3 or more asterisks, with or without spaces.
    |> String.replace(~r/(?:\*\s*){3,}/, " ")

    # 7. Strip Project Gutenberg Boundary Markers (e.g., = = = PG31993 = = =)
    |> String.replace(~r/=\s*=\s*=\s*PG\d+\s*=\s*=\s*=/i, " ")
    
    # 8. The Great Collapse: Crushes newlines, tabs, and multi-spaces into a single space
    |> String.replace(~r/\s+/, " ")
    
    # 9. Clean up any trailing/leading artifacts
    |> String.trim()
  end

  defp clean_text(:subtitles, raw_text) do
    raw_text
    # 1. Strip Musical Notes: Removes the stray ♪ symbols used for singing
    |> String.replace(~r/♪/, " ")

    # 2. Strip Audio Cues: Removes anything in [brackets] or (parentheses)
    # The 's' modifier allows it to match across rogue newlines.
    |> String.replace(~r/\[.*?\]|\(.*?\)/s, " ")

    # 3. Strip Subtitle Credits: Destroys the whole line if it contains captioning watermarks
    # The 'm' modifier anchors ^ and $ to individual lines, 'i' ignores case.
    |> String.replace(~r/^(?:CAPTIONING MADE POSSIBLE|Sub Provided By|Sync and corrections).*?$/mi, " ")

    # 4. Strip Speaker Tags: Matches ALL CAPS NAMES followed by a colon (e.g., COOPER:, OTTO:)
    # Matches the tag at the start of a line, and consumes any trailing spaces or newlines.
    |> String.replace(~r/^[A-Z0-9\s\.\-']+:\s*\n?/m, " ")

    # 5. Strip Dialogue Dashes: Subtitles often use "- " to indicate a new speaker on screen
    |> String.replace(~r/^-\s*/m, " ")

    # 6. The Great Collapse: Crushes newlines, tabs, and multi-spaces into a single space
    |> String.replace(~r/\s+/, " ")
    
    # 7. Clean up any trailing/leading artifacts
    |> String.trim()
  end

  # The generic fallback for all other datasets (Wiki, Gutenberg, etc.)
  defp clean_text(:bnc, raw_text) do
    String.replace(raw_text, ~r/\s+/, " ")
  end

  # =========================================================================
  # 🔤 ASCII NORMALIZATION
  # =========================================================================
  defp normalize_char(c) do
    cond do
      c < 128 -> c              # ASCII passthrough
      
      # Common accented Latin — map to base character
      c in 0xC0..0xC5 -> ?A     # À Á Â Ã Ä Å
      c in 0xC8..0xCB -> ?E     # È É Ê Ë
      c in 0xCC..0xCF -> ?I     # Ì Í Î Ï
      c in 0xD2..0xD6 -> ?O     # Ò Ó Ô Õ Ö
      c in 0xD9..0xDC -> ?U     # Ù Ú Û Ü
      c in 0xE0..0xE5 -> ?a     # à á â ã ä å
      c in 0xE8..0xEB -> ?e     # è é ê ë
      c in 0xEC..0xEF -> ?i     # ì í î ï
      c in 0xF2..0xF6 -> ?o     # ò ó ô õ ö
      c in 0xF9..0xFC -> ?u     # ù ú û ü
      c == 0xD1 -> ?N           # Ñ
      c == 0xF1 -> ?n           # ñ
      c == 0xC7 -> ?C           # Ç
      c == 0xE7 -> ?c           # ç
      c == 0xDF -> ?s           # ß -> ss would be ideal but single char is fine
      c == 0xD8 -> ?O           # Ø
      c == 0xF8 -> ?o           # ø
      c == 0xC6 -> ?A           # Æ
      c == 0xE6 -> ?a           # æ
  
      # Smart quotes -> straight quotes
      c in [0x2018, 0x2019] -> ?'
      c in [0x201C, 0x201D] -> ?"
      
      # Dashes
      c in [0x2013, 0x2014] -> ?-   # en-dash, em-dash
      
      # Ellipsis
      c == 0x2026 -> ?.
      
      # Everything else — use a dedicated replacement token
      # Use ASCII 1 (SOH) which never appears naturally in text
      true -> 1
    end
  end
end
