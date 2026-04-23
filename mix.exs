defmodule SinkSsm.MixProject do
  use Mix.Project

  def project do
    [
      app: :sink_ssm,
      version: "0.1.0",
      elixir: "~> 1.14",
      start_permanent: Mix.env() == :prod,
      deps: deps()
    ]
  end

  def application do
    [
      extra_applications: [:logger]
    ]
  end

  defp deps do
    [
      {:nx, "~> 0.11.0"},
      {:exla, "~> 0.11.0"},
      {:jason, "~> 1.4"}
    ]
  end
end
