# Fish image tutorial dataset

Sixteen photographs: eight goldfish and eight ocellaris clownfish. These are a small workflow demonstration, not a fish-identification benchmark. The classifier always chooses one of these two labels, including for unrelated images.

`labels.csv` uses the same `filename,label,group_id` format as an uploaded image ZIP. Each selected photograph comes from a different photographer within its class; known same-session image sequences were excluded. Unknown relationships between photographed fish may remain. Keep related photos together if extending this dataset.

Images are unmodified Wikimedia thumbnails (up to 960 pixels wide), except for resizing performed by Wikimedia. In-app previews apply the normal orientation, resize, and center crop. Each file retains its individual license below; this repository does not relicense the photos. Public-domain and CC0 files remain under their stated dedications.

| File | Subject | Creator | License | Source |
| --- | --- | --- | --- | --- |
| [goldfish-1.jpg](images/goldfish-1.jpg) | goldfish | Jackson Kusack | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Carassius_auratus_197778318.jpg) |
| [goldfish-2.jpg](images/goldfish-2.jpg) | goldfish | James St. John | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Carassius_auratus_auratus_(goldfish)_1.jpg) |
| [goldfish-3.jpg](images/goldfish-3.jpg) | goldfish | IssamBarhoumi | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Carassius_auratus_black_telescope.jpg) |
| [goldfish-4.jpg](images/goldfish-4.jpg) | goldfish | Ry362 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Common_Goldfish_White.jpg) |
| [goldfish-5.jpg](images/goldfish-5.jpg) | goldfish | No machine-readable author provided. Heptagon assumed (based on copyright claims). | [Public domain](https://creativecommons.org/publicdomain/mark/1.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Goldfish3.jpg) |
| [goldfish-6.jpg](images/goldfish-6.jpg) | goldfish | Bjwebb at English Wikipedia | [Public domain](https://creativecommons.org/publicdomain/mark/1.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Common_goldfish.JPG) |
| [goldfish-7.jpg](images/goldfish-7.jpg) | goldfish | Fantailfan at English Wikipedia | [Public domain](https://creativecommons.org/publicdomain/mark/1.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fan_tailed_goldfish.jpg) |
| [goldfish-8.jpg](images/goldfish-8.jpg) | goldfish | AJ Gray | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Exotic_goldfish_diversity.jpg) |
| [clownfish-1.jpg](images/clownfish-1.jpg) | clownfish | Nick Hobgood | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_(Clown_anemonefish)_by_Nick_Hobgood.jpg) |
| [clownfish-2.jpg](images/clownfish-2.jpg) | clownfish | Amada44 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_-_5912.jpg) |
| [clownfish-3.jpg](images/clownfish-3.jpg) | clownfish | Photo by David J. Stang | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_30zz.jpg) |
| [clownfish-4.jpg](images/clownfish-4.jpg) | clownfish | Don Kitson | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_5.JPG) |
| [clownfish-5.jpg](images/clownfish-5.jpg) | clownfish | André Fonseca | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_6.JPG) |
| [clownfish-6.jpg](images/clownfish-6.jpg) | clownfish | FakirNL | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_in_Ouwehands_Dierenpark_01.jpg) |
| [clownfish-7.jpg](images/clownfish-7.jpg) | clownfish | Raimond Spekking | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Clownfisch_(Amphiprion_ocellaris).jpg) |
| [clownfish-8.jpg](images/clownfish-8.jpg) | clownfish | Holger Krisp | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Falsche_Clownfisch_Amphiprion_ocellaris.jpg) |

The machine-readable [source manifest](sources.json) records the file pages, creators, license links, thumbnail URLs, and SHA-256 hashes of the exact distributed bytes.

To try ZIP import, zip this directory so `labels.csv` and `images/` remain together. The tutorial uses the same preprocessing and training pipeline as user datasets. See the [fish examples guide](../../docs/fish-examples.md) for the guided training flow, saved reference results, and evaluation limitations.
