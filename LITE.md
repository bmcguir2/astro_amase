# Maintaining AstroAmase Lite

The public entry point opens [the upload notebook in Colab](https://colab.research.google.com/github/bmcguir2/astro_amase/blob/astroamase-lite/docs/downloads/AstroAmase_Lite_Integrated.ipynb). The [project page](https://bmcguir2.github.io/astro_amase/) forwards visitors to the same notebook.

Run the distribution checks from the repository root.

```sh
python3 -m unittest discover -s tests -p 'test_lite*.py' -v
```

To try a local change, open Colab and choose **File → Upload notebook**. Select the local copy of [the notebook](docs/downloads/AstroAmase_Lite_Integrated.ipynb). In a fresh CPU session, click **▶** beside **Upload a spectrum** and select a spectrum with a known result. Check the suggested assignments and open the plot from the downloaded ZIP.

For changes to catalogs or the fitter, compare results on representative spectra and record the version and settings used. See the [software and spectroscopy credits](LITE-NOTICES.md).
